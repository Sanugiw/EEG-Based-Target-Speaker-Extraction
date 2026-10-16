"""Frozen DAC front-end + the training losses (phases 1-3 of the poster's schedule).

The codec is never trained: it only provides (a) Z_mix for the model's input, (b) Z_tgt, the latent
of the attended speaker, as the phase-1 regression target, and (c) the RVQ + decoder that turn the
predicted latent back into a waveform for the perceptual (mel) loss and for SI-SDR / STOI.

Note the decoder's group delay: decode(encode(x)) comes back a few samples short at the front
(8 samples for the 16 kHz model).  Left uncorrected it costs >10 dB of SI-SDR and makes the mel
loss compare misaligned frames, so the delay is measured once at construction and compensated.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import dac
import config as C


class FrozenDAC(nn.Module):
    def __init__(self, device="cuda", n_quantizers=None, sr=None, calibrate=True):
        super().__init__()
        self.sr = sr or C.CODEC_SR
        self.nq = n_quantizers or C.N_QUANTIZERS
        self.device = device
        path = dac.utils.download(model_type="44khz" if self.sr == 44100 else "16khz")
        self.dac = dac.DAC.load(path).to(device).eval()
        for p in self.dac.parameters():
            p.requires_grad_(False)
        self.delay = self._calibrate() if calibrate else 8

    @torch.no_grad()
    def _calibrate(self, n=16000, span=64):
        """Samples the decoder output is shifted by, found by cross-correlation on a test signal."""
        t = torch.arange(n, device=self.device).float() / self.sr
        x = (torch.sin(2 * np.pi * 220 * t) * torch.sin(2 * np.pi * 3 * t)).unsqueeze(0) * 0.3
        y = self._decode_raw(self.encode(x))
        m = min(x.shape[-1], y.shape[-1]) - span
        best = max(((si_sdr(y[:, max(s, 0):max(s, 0) + m], x[:, max(-s, 0):max(-s, 0) + m]).item(), s)
                    for s in range(-span, span + 1)))
        return -best[1]           # y[k] == x[k - delay]  ->  pad `delay` zeros in front of y

    @torch.no_grad()
    def encode(self, wav):                      # (B,T) -> (B,1024,Tc)
        return self.dac.encoder(self.dac.preprocess(wav.unsqueeze(1), self.sr))

    def _decode_raw(self, z):
        z_q, codes, *_ = self.dac.quantizer(z, self.nq)
        return self.dac.decode(z_q).squeeze(1)

    def decode(self, z, length=None):
        """Latent -> waveform aligned with (and padded/trimmed to) the original input.

        The RVQ uses a straight-through estimator, so gradients do reach z.
        """
        z_q, codes, *_ = self.dac.quantizer(z, self.nq)
        y = self.dac.decode(z_q).squeeze(1)
        if self.delay > 0:
            y = F.pad(y, (self.delay, 0))
        elif self.delay < 0:
            y = y[:, -self.delay:]
        if length is not None:
            y = F.pad(y[:, :length], (0, max(0, length - y.shape[-1])))
        return y, codes


class MultiResMel(nn.Module):
    """Multi-resolution log-mel L1 ('Mel ramp-up' / 'Mel hold' phases)."""

    def __init__(self, sr=None, n_ffts=None, n_mels=None, device="cuda"):
        super().__init__()
        import torchaudio
        sr = sr or C.CODEC_SR
        n_ffts = n_ffts or C.MEL_NFFT
        n_mels = n_mels or C.MEL_BANDS
        self.specs = nn.ModuleList([
            torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=n, hop_length=n // 4,
                                                 win_length=n, n_mels=m, power=1.0, center=True)
            for n, m in zip(n_ffts, n_mels)]).to(device)

    def forward(self, est, ref):
        loss = 0.0
        for s in self.specs:
            a, b = s(est.float()), s(ref.float())
            loss = loss + F.l1_loss(torch.log(a.clamp_min(1e-5)), torch.log(b.clamp_min(1e-5)))
        return loss / len(self.specs)


def si_sdr(est, ref, eps=1e-8):
    """(B,T) -> (B,) scale-invariant SDR in dB."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    t = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10((t.pow(2).sum(-1) + eps) / ((est - t).pow(2).sum(-1) + eps))


def stoi_batch(est, ref, sr=None, extended=False, max_items=16):
    """Mean (E)STOI over a batch, on CPU via pystoi. Silent references are skipped."""
    from pystoi import stoi as _stoi
    sr = sr or C.CODEC_SR
    e = est.detach().float().cpu().numpy()
    r = ref.detach().float().cpu().numpy()
    vals = []
    for i in range(min(len(e), max_items)):
        if np.abs(r[i]).max() < 1e-4:
            continue
        try:
            vals.append(float(_stoi(r[i], e[i], sr, extended=extended)))
        except Exception:
            pass
    return float(np.mean(vals)) if vals else float("nan")


def state_loss(logits, target):
    """Frame-wise attended-speaker CE; frames with an unknown speaker (-1) are ignored."""
    if logits is None:
        z = torch.zeros((), device=target.device)
        return z, torch.tensor(float("nan"), device=target.device)
    ce = F.cross_entropy(logits.reshape(-1, 2), target.reshape(-1), ignore_index=-1)
    with torch.no_grad():
        m = target >= 0
        acc = (logits.argmax(-1)[m] == target[m]).float().mean() if m.any() \
            else torch.tensor(float("nan"), device=target.device)
    return ce, acc


# ------------------------------------------------------------------ adversarial phases (4-5)
class AudioDiscriminator(nn.Module):
    """The poster's discriminator: DC-offset removal + peak norm -> MPD (periods 2,3,5,7,11) and a
    multi-band multi-resolution complex-STFT discriminator (DAC's MRD at 2048/1024/512).

    DAC publishes no discriminator weights, so this one is trained from scratch (the
    'disc_pretrain' phase). It runs in fp32: the STFT front-end does not support bf16.
    """

    def __init__(self, sr=None):
        super().__init__()
        from dac.model.discriminator import Discriminator
        self.d = Discriminator(sample_rate=sr or C.CODEC_SR)

    def forward(self, wav):                     # (B,T) -> list (per sub-discriminator) of fmaps
        with torch.autocast("cuda", enabled=False):
            return self.d(wav.float().unsqueeze(1))


def random_crops(est, ref, n):
    """The same random n-sample crop of est and ref for every item."""
    T = est.shape[-1]
    if n >= T:
        return est, ref
    s = torch.randint(0, T - n + 1, (est.shape[0],), device=est.device)
    idx = s[:, None] + torch.arange(n, device=est.device)[None]
    return est.gather(1, idx), ref.gather(1, idx)


def disc_loss(disc, fake, real):
    """LSGAN discriminator loss: real -> 1, fake -> 0 (fake is detached)."""
    loss = 0.0
    for f, r in zip(disc(fake.detach()), disc(real)):
        loss = loss + f[-1].pow(2).mean() + (1 - r[-1]).pow(2).mean()
    return loss


def gen_adv_loss(disc, fake, real):
    """-> (LSGAN generator loss, feature-matching L1 against the real feature maps)."""
    d_fake = disc(fake)
    with torch.no_grad():
        d_real = disc(real)
    adv = sum((1 - f[-1]).pow(2).mean() for f in d_fake)
    fm = sum(F.l1_loss(a, b) for df, dr in zip(d_fake, d_real) for a, b in zip(df[:-1], dr[:-1]))
    return adv, fm


def sisdr_loss(est, ref, ok, floor=-30.0):
    """Mean -SI-SDR (dB) over items whose reference is not ~silent; clamped so a silent or badly
    wrong window cannot dominate the batch."""
    if not ok.any():
        return est.new_zeros(())
    return -si_sdr(est.float()[ok], ref.float()[ok]).clamp(min=floor).mean()
