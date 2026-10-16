"""
SAASDNet (Ding et al., ICASSP 2026) adapted to the left/right AASD dataset.

  EEG encoder  MMAEnc : Gated Multi-Resolution (GMR) per sub-band  ->  Multi-Band Aggregation (MBA)
  Speech enc.         : pre-extracted (frozen wav2vec 2.0 / Mel) features -> 1x1 conv projection (shared by both ears)
  StreamSAG           : stability-aware gate that mixes the current window with the running state
  Pairwise matcher    : Pearson correlation between the state z_t and each ear's speech
Prediction for a window = argmax over {left, right} of the correlation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):                                   # (B, T, D)
        return x + self.pe[:, : x.size(1)]


def _transformer(d_model, heads, layers, dropout):
    layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)


class GMR(nn.Module):
    """
    Gated Multi-Resolution module for ONE sub-band: (B, C, T) -> (B, D, T).
      f_s   = PWConv(DConv_{k_s,d_s}(E))                  (Eq. 1)   (k,d) in {(3,1),(7,2),(15,4)}
      g     = Softmax(Conv1x1([f_1; f_2; f_3])) in R^{3xT}  (Eq. 2)
      F_gmr = sum_s g_s * f_s + 1x1 residual projection of E
    extra_norm=True adds GroupNorm+GELU after each PWConv (NOT in the paper; stability option).
    """
    BRANCHES = ((3, 1), (7, 2), (15, 4))

    def __init__(self, n_ch, d_model, extra_norm=False):
        super().__init__()
        self.dw = nn.ModuleList([nn.Conv1d(n_ch, n_ch, k, padding=d * (k - 1) // 2, dilation=d,
                                           groups=n_ch, bias=False) for k, d in self.BRANCHES])
        self.pw = nn.ModuleList([nn.Conv1d(n_ch, d_model, 1) for _ in self.BRANCHES])
        self.norm = nn.ModuleList([nn.GroupNorm(1, d_model) for _ in self.BRANCHES]) if extra_norm else None
        self.gate = nn.Conv1d(3 * d_model, 3, 1)
        self.res = nn.Conv1d(n_ch, d_model, 1)

    def forward(self, x):
        f = [pw(dw(x)) for dw, pw in zip(self.dw, self.pw)]
        if self.norm is not None:
            f = [F.gelu(n(v)) for n, v in zip(self.norm, f)]
        g = torch.softmax(self.gate(torch.cat(f, dim=1)), dim=1)            # (B, 3, T)
        fused = sum(g[:, i:i + 1] * f[i] for i in range(3))
        return fused + self.res(x)


class MMAEnc(nn.Module):
    """(B, N, C, T) -> (B, D, T)"""

    def __init__(self, n_bands, n_ch, d_model, heads, temp_layers, dropout, gmr_extra_norm=False):
        super().__init__()
        self.gmr = nn.ModuleList([GMR(n_ch, d_model, gmr_extra_norm) for _ in range(n_bands)])
        self.band_enc = nn.Parameter(torch.randn(n_bands, d_model, 1) * 0.02)   # learnable band encodings H
        self.band_tf = _transformer(d_model, heads, 1, dropout)                 # BandTF (4 heads, across bands)
        self.q = nn.Parameter(torch.randn(d_model) * d_model ** -0.5)           # learnable band query q
        self.adapter = nn.Conv1d(d_model, d_model, 1)                           # A(.) 1x1 linear adapter
        self.pos = PositionalEncoding(d_model)
        self.temp_tf = _transformer(d_model, heads, temp_layers, dropout)       # TempTF^(2) (4 heads, over time)

    def forward(self, x):
        f = torch.stack([m(x[:, n]) for n, m in enumerate(self.gmr)], dim=1)   # (B, N, D, T)
        B, N, D, T = f.shape
        h = (f + self.band_enc).permute(0, 3, 1, 2).reshape(B * T, N, D)
        h = self.band_tf(h).reshape(B, T, N, D).permute(0, 2, 3, 1)            # F, (B, N, D, T)   Eq. 3
        w = torch.softmax(torch.einsum("bndt,d->bnt", h, self.q), dim=1)       # band weights      Eq. 4
        fused = self.adapter((w.unsqueeze(2) * h).sum(1))                      # A(F_hat), (B, D, T)
        out = self.temp_tf(self.pos(fused.transpose(1, 2)))                    # e_t               Eq. 5
        return out.transpose(1, 2)


class PowerEnc(nn.Module):
    """
    NOT in the paper. Log band-power per (band, channel) over the window -> D-dim embedding.
    Captures lateralised alpha/beta power (the main spatial-attention cue in left/right AASD), which the
    zero-mean signal path + Pearson matcher cannot expose. (B, N, C, T) -> (B, D)
    """

    def __init__(self, n_bands, n_ch, d_model, dropout):
        super().__init__()
        self.bn = nn.BatchNorm1d(n_bands * n_ch)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_bands * n_ch, d_model), nn.GELU(),
                                  nn.Linear(d_model, d_model))

    def forward(self, x):
        f = torch.log(x.var(-1) + 1e-4).flatten(1)
        return self.proj(self.bn(f))


class EnvDecoder(nn.Module):
    """
    NOT in the paper. Low-capacity linear backward model: a single temporal conv from the slow EEG bands
    (delta+theta, all channels) to ONE channel, correlated with each ear's speech envelope (mean over the speech
    feature dims). A few thousand parameters, so unlike the deep Pearson matcher it cannot memorise stimuli.
    (M, n_slow*C, T) -> (M, T)
    """

    def __init__(self, n_in, kernel=65, dropout=0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.conv = nn.Conv1d(n_in, 1, kernel, padding=kernel // 2)

    def forward(self, x):
        return self.conv(self.drop(x)).squeeze(1)


class StreamSAG(nn.Module):
    """
    Stability-aware gate (Eqs. 6-9).
    forward(e, pw, state, reset): e (B, L, D, T); pw (B, L, D) or None (band-power embedding, smoothed with the
    same gate as e); state = (z_prev (B,D,T), p_prev (B,2), zp_prev (B,D)) carried over from the previous TBPTT
    step (None = start of stream); reset (B,) bool zero-initialises the state of the rows that start a new trial.
    Returns z (B,L,D,T), speaker logits (B,L,2), new_state.
    The speaker head reads [mean_t, std_t] of the state (+ band-power embedding) instead of only mean_t.
    """

    def __init__(self, d_model, hidden=64, gate_init=0.7, use_power=True, dropout=0.3):
        super().__init__()
        self.use_power = use_power
        n_in = d_model * (3 if use_power else 2)
        self.spk = nn.Sequential(nn.LayerNorm(n_in), nn.Dropout(dropout), nn.Linear(n_in, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 2))                    # hidden 64, 2 logits
        self.Wg = nn.Linear(2, d_model, bias=False)                                          # W_g in R^{D x 2}
        nn.init.zeros_(self.Wg.weight)
        self.beta = nn.Parameter(torch.full((d_model,), math.log(gate_init / (1 - gate_init))))  # sigma(beta)=0.7

    def head(self, x, pw):
        """x (B, D, T), pw (B, D) or None -> (B, 2) speaker logits."""
        f = [x.mean(-1), x.std(-1)]
        if self.use_power:
            f.append(pw)
        return self.spk(torch.cat(f, dim=-1))

    def forward(self, e, pw=None, state=None, reset=None):
        B, L, D, T = e.shape
        if self.use_power and pw is None:
            raise ValueError("use_power=True needs the band-power embedding")
        if state is None:
            z_prev = e.new_zeros(B, D, T)
            p_prev = e.new_full((B, 2), 0.5)
            zp_prev = e.new_zeros(B, D)
        else:
            z_prev, p_prev, zp_prev = state
            if reset is not None:
                keep = (~reset).to(e.dtype)
                z_prev = z_prev * keep[:, None, None]
                zp_prev = zp_prev * keep[:, None]
                p_prev = p_prev * keep[:, None] + 0.5 * (1 - keep[:, None])
        zs, logits = [], []
        for t in range(L):
            e_t = e[:, t]
            pw_t = pw[:, t] if self.use_power else None
            p_hat = torch.softmax(self.head(e_t.detach(), None if pw_t is None else pw_t.detach()), dim=-1)  # Eq. 6
            c = p_hat.max(dim=-1).values                                        # confidence      Eq. 7
            v = 0.5 * (p_hat - p_prev).abs().sum(dim=-1)                        # volatility      Eq. 7
            g = torch.sigmoid(self.Wg(torch.stack([c, v], dim=-1)) + self.beta).unsqueeze(-1)   # Eq. 8
            z = g * e_t + (1 - g) * z_prev                                      # Eq. 9
            zp = g.squeeze(-1) * pw_t + (1 - g.squeeze(-1)) * zp_prev if self.use_power else zp_prev
            zs.append(z)
            logits.append(self.head(z, zp if self.use_power else None))
            p_prev = torch.softmax(self.head(z.detach(), zp.detach() if self.use_power else None), dim=-1).detach()
            z_prev, zp_prev = z, zp
        return torch.stack(zs, 1), torch.stack(logits, 1), (z_prev, p_prev, zp_prev)


def pearson(a, b):
    """a, b: (..., D, T) -> (...). Per-dimension time-centred, correlation over the flattened D*T."""
    a = (a - a.mean(-1, keepdim=True)).flatten(-2)
    b = (b - b.mean(-1, keepdim=True)).flatten(-2)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)


class SAASDNet(nn.Module):
    ENC_CHUNK = 128     # max windows per encoder call (keeps B*T under the fused-kernel 65535 limit)

    def __init__(self, n_bands, n_channels, speech_dim, d_model=64, heads=4, temp_layers=2,
                 dropout=0.2, sag_hidden=64, gate_init=0.7, gmr_extra_norm=False,
                 use_power=True, decision="fuse", pair_scale=10.0, head_dropout=0.3, use_env=False, env_bands=2,
                 aug_noise=0.0, aug_chdrop=0.0):
        """
        use_power / fuse / pair_scale / head_dropout / aug_* are deviations from the paper
        (use_power=False, decision="pair", pair_scale=1, aug 0 = paper-faithful).
        decision: "pair" = correlations only (paper), "spk" = speaker head only,
        "fuse" = pair_scale * corr + speaker-head logits, "spk_env" = speaker head + envelope decoder.
        """
        super().__init__()
        self.d_model, self.decision = d_model, decision
        self.aug_noise, self.aug_chdrop = aug_noise, aug_chdrop
        self.encoders_frozen = False
        self.eeg_enc = MMAEnc(n_bands, n_channels, d_model, heads, temp_layers, dropout, gmr_extra_norm)
        self.pow_enc = PowerEnc(n_bands, n_channels, d_model, dropout) if use_power else None
        self.speech_proj = nn.Conv1d(speech_dim, d_model, 1)
        self.env_bands = env_bands
        self.env_dec = EnvDecoder(env_bands * n_channels) if use_env else None
        self.env_log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.sag = StreamSAG(d_model, sag_hidden, gate_init, use_power, head_dropout)
        self.log_scale = nn.Parameter(torch.tensor(math.log(pair_scale)))        # learnable temperature

    def _encoders(self):
        return [m for m in (self.eeg_enc, self.pow_enc, self.speech_proj, self.env_dec) if m is not None]

    def set_encoders_frozen(self, frozen):
        """Stage 2: EEG + speech encoders frozen (no grads, eval mode). Stages 1/3: trainable."""
        self.encoders_frozen = frozen
        for m in self._encoders():
            for p in m.parameters():
                p.requires_grad_(not frozen)
        self.log_scale.requires_grad_(not frozen)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.encoders_frozen:
            for m in self._encoders():
                m.eval()
        return self

    def _augment(self, x):
        """x (M, N, C, T), training only: additive Gaussian noise + random channel dropout."""
        if self.aug_noise > 0:
            x = x + self.aug_noise * torch.randn_like(x)
        if self.aug_chdrop > 0:
            keep = (torch.rand(x.shape[0], 1, x.shape[2], 1, device=x.device) > self.aug_chdrop).to(x.dtype)
            x = x * keep
        return x

    def forward(self, eeg, speech, mode="stream", state=None, reset=None):
        """
        eeg (B, L, N, C, T), speech (B, L, 2, Ds, T)
        mode "stream": StreamSAG state z_t decides  (stages 2, 3, streaming inference); `state`/`reset` carry the
                       state across TBPTT steps.
        mode "window": every window decided on its own EEG embedding e_t  (stage 1, non-streaming)
        -> dict(corr (B,L,2) raw Pearson, pair (B,L,2) scaled Pearson logits, spk (B,L,2) head logits,
                logits (B,L,2) decision logits, state)
        """
        B, L = eeg.shape[:2]
        T = eeg.shape[-1]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.encoders_frozen):
            flat = eeg.flatten(0, 1)
            if self.training and not self.encoders_frozen:
                flat = self._augment(flat)
            e = torch.cat([self.eeg_enc(c) for c in flat.split(self.ENC_CHUNK)], dim=0)
            e = e.reshape(B, L, self.d_model, T)
            pw = None
            if self.pow_enc is not None:
                pw = torch.cat([self.pow_enc(c) for c in flat.split(self.ENC_CHUNK)], dim=0)
                pw = pw.reshape(B, L, self.d_model)
            env = None
            if self.env_dec is not None:
                xe = torch.cat([self.env_dec(c.flatten(1, 2)) for c in flat[:, :self.env_bands].split(self.ENC_CHUNK)], 0)
                xe = xe.reshape(B, L, T)
                se = speech.mean(3)                                                   # (B, L, 2, T) envelope
                env = torch.stack([pearson(xe[:, :, None], se[:, :, 0, None]),
                                   pearson(xe[:, :, None], se[:, :, 1, None])], dim=-1) * self.env_log_scale.exp()
            s = self.speech_proj(speech.flatten(0, 2)).reshape(B, L, 2, self.d_model, T)
        if mode == "window":
            x = e
            spk = torch.stack([self.sag.head(e[:, t], None if pw is None else pw[:, t]) for t in range(L)], 1)
            new_state = None
        else:
            x, spk, new_state = self.sag(e, pw, state, reset)
        corr = torch.stack([pearson(x, s[:, :, 0]), pearson(x, s[:, :, 1])], dim=-1)
        pair = corr * self.log_scale.exp()
        logits = {"pair": pair, "spk": spk, "fuse": pair + spk,
                  "spk_env": spk + (env if env is not None else 0)}[self.decision]
        return {"corr": corr, "pair": pair, "spk": spk, "env": env, "logits": logits, "state": new_state}
