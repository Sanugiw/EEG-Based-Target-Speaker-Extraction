"""wav2vec 2.0 speech latents for the SoloSpeech extractor, with a trained bridge back to the frozen DAC decoder.

    python -m src.eeg_diffusion.solospeech.w2v            # train the bridge, measure its ceiling, compute latent stats

Variant `speech: w2v` (config.yaml / --speech w2v): every speech ENCODER is wav2vec, the DECODER is unchanged.
  encoder  facebook/wav2vec2-large-xlsr-53 (frozen; the checkpoint src/sgad, src/saasdnet and src/Encoder_NODE use),
           hidden_states[12] = output of transformer block 12 of 24, 1024-d. Input: each 4 s window normalised to
           zero mean / unit variance (as in Encoder_NODE) and padded by 80 samples on both sides, so 64 000 samples
           give exactly 200 frames at 50 Hz, the DAC grid (frame centres 40 samples = 2.5 ms before DAC's).
           Only blocks 1..13 are kept (block 13 is never used: it only keeps hidden_states[12] before the final
           layer norm, exactly as in the full model).
  bridge   wav2vec features cannot be decoded, so a small non-causal 1-D conv net maps them to the continuous DAC
           latent (1024-d, 50 Hz), trained once on CLEAN talker channels of the TRAIN stimuli (MSE on standardised
           DAC latents) and then frozen. Decoding = bridge -> RVQ (12 codebooks) -> DAC decoder (unchanged).
  ceiling  SI-SDR of decode(bridge(w2v(x))) against clean x on validation stimuli, next to the DAC round trip:
           the best any w2v-space model can reach.
Outputs: checkpoints/eeg_diffusion/solospeech/w2v_bridge/{bridge.pt, ceiling.json, history.csv},
         cache/eeg_diffusion/solospeech/latent_stats_w2v.pt (mixture / target stats of w2v latents, train windows).
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import Data, Windows
from .frozen import ROOT, freeze, frozen_dac, load_cfg
from .metrics import si_sdr_torch

W2V_MODEL = "facebook/wav2vec2-large-xlsr-53"
BRIDGE_DIR = ROOT / "checkpoints/eeg_diffusion/solospeech/w2v_bridge"


class FrozenW2V(nn.Module):
    def __init__(self, device="cuda", layer=12, pad=80):
        super().__init__()
        from transformers import Wav2Vec2Model
        m = Wav2Vec2Model.from_pretrained(W2V_MODEL)
        m.encoder.layers = m.encoder.layers[:layer + 1]          # hidden_states[layer] is unchanged by this
        self.m, self.layer, self.pad = freeze(m.to(device)), layer, pad

    @torch.no_grad()
    def encode(self, wav):                                       # (B, N) 16 kHz -> (B, 1024, N / 320)
        w = (wav - wav.mean(-1, keepdim=True)) / (wav.var(-1, keepdim=True) + 1e-7).sqrt()
        w = F.pad(w, (self.pad, self.pad))
        with torch.autocast("cuda", dtype=torch.float16):
            hs = self.m(w, output_hidden_states=True).hidden_states[self.layer]
        return hs.float().transpose(1, 2)


class ResBlock(nn.Module):
    def __init__(self, d, k=5, dil=1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=dil * (k - 1) // 2, dilation=dil)
        self.norm = nn.GroupNorm(1, d)
        self.ff = nn.Conv1d(d, d, 1)

    def forward(self, x):
        return x + self.ff(F.gelu(self.norm(self.conv(x))))


class Bridge(nn.Module):
    """Raw w2v features (B, 1024, T) -> raw continuous DAC latent (B, 1024, T); standardisation inside."""

    def __init__(self, stats_in, stats_out, d=512, n_blocks=6):
        super().__init__()
        for k, s in (("in", stats_in), ("out", stats_out)):
            self.register_buffer(f"{k}_mean", s["mean"].view(1, -1, 1).clone())
            self.register_buffer(f"{k}_std", s["std"].view(1, -1, 1).clone())
        self.inp = nn.Conv1d(1024, d, 1)
        self.blocks = nn.Sequential(*[ResBlock(d, dil=2 ** (i % 3)) for i in range(n_blocks)])
        self.out = nn.Conv1d(d, 1024, 1)

    def forward_norm(self, x):                                   # standardised in -> standardised out
        return self.out(self.blocks(self.inp((x - self.in_mean) / self.in_std)))

    def forward(self, x):
        return self.forward_norm(x) * self.out_std + self.out_mean


class W2VCodec:
    """Encoder = wav2vec, decoder = bridge + frozen DAC: the same interface as FrozenDAC (encode / decode / dac)."""

    def __init__(self, device="cuda", layer=12):
        self.w2v = FrozenW2V(device, layer)
        self.codec = frozen_dac(device)
        ck = torch.load(BRIDGE_DIR / "bridge.pt", map_location="cpu", weights_only=False)
        self.bridge = freeze(Bridge(ck["stats_in"], ck["stats_out"]).to(device))
        self.bridge.load_state_dict(ck["model"])
        self.dac, self.delay = self.codec.dac, self.codec.delay

    def encode(self, wav):
        return self.w2v.encode(wav)

    @torch.no_grad()
    def decode(self, z, length):
        return self.codec.decode(self.bridge(z.float()), length)


def make_codec(cfg, device="cuda"):
    if cfg["model"].get("speech", "dac") == "w2v":
        return W2VCodec(device, cfg["model"].get("w2v_layer", 12))
    return frozen_dac(device)


def stats_path(cfg):
    name = "latent_stats_w2v.pt" if cfg["model"].get("speech", "dac") == "w2v" else "latent_stats.pt"
    return ROOT / cfg["paths"]["cache"] / name


# ---------------------------------------------------------------- bridge training
def clean_windows(data, split, n, rng):
    """n random 4 s crops of single clean talker channels from the presented stimuli of a split."""
    mixes = sorted({l["mix_file"] for l in data.split(split)})
    out = []
    for _ in range(n):
        x = data.audio[mixes[rng.integers(len(mixes))]]
        s0 = int(rng.integers(0, x.shape[1] - data.win))
        out.append(x[rng.integers(2), s0:s0 + data.win])
    return torch.from_numpy(np.stack(out)).float()


@torch.no_grad()
def channel_stats(encode, batches):
    s = s2 = n = 0
    for x in batches:
        z = encode(x).double()
        s, s2, n = s + z.sum((0, 2)), s2 + (z ** 2).sum((0, 2)), n + z.shape[0] * z.shape[2]
    mean = s / n
    return dict(mean=mean.float().cpu(), std=(s2 / n - mean ** 2).clamp_min(1e-8).sqrt().float().cpu())


def train_bridge(data, w2v, dac, device, steps, bs, lr=3e-4):
    rng = np.random.default_rng(0)
    stat_batches = [clean_windows(data, "train", 16, rng).to(device) for _ in range(32)]
    st_in, st_out = channel_stats(w2v.encode, stat_batches), channel_stats(dac.encode, stat_batches)
    br = Bridge(st_in, st_out).to(device)
    print(f"bridge: {sum(p.numel() for p in br.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(br.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    val = [clean_windows(data, "val", 16, np.random.default_rng(1)).to(device) for _ in range(4)]
    hist, t0 = [], time.time()
    for step in range(1, steps + 1):
        x = clean_windows(data, "train", bs, rng).to(device)
        x = x * 10 ** (torch.empty(bs, 1, device=device).uniform_(-6, 6) / 20)
        with torch.no_grad():
            zi, zo = w2v.encode(x), (dac.encode(x) - br.out_mean) / br.out_std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(br.forward_norm(zi).float(), zo)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(br.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            br.eval()
            with torch.no_grad():
                vl = np.mean([F.mse_loss(br.forward_norm(w2v.encode(v)),
                                         (dac.encode(v) - br.out_mean) / br.out_std).item() for v in val])
                v = val[0]
                vs = si_sdr_torch(dac.decode(br(w2v.encode(v)), v.shape[1]), v).mean().item()
            br.train()
            hist.append(dict(step=step, train_mse=loss.item(), val_mse=vl, val_sisdr=vs, sec=time.time() - t0))
            print(" ".join(f"{k} {v:.4g}" for k, v in hist[-1].items()), flush=True)
    return br.eval(), st_in, st_out, hist


@torch.no_grad()
def ceiling(data, w2v, br, dac, device, n=256):
    """SI-SDR against clean single talkers on validation stimuli: bridge path vs. the DAC round trip."""
    rows = []
    for i in range(0, n, 16):
        x = clean_windows(data, "val", 16, np.random.default_rng(100 + i)).to(device)
        rows.append(torch.stack([si_sdr_torch(dac.decode(br(w2v.encode(x)), x.shape[1]), x),
                                 si_sdr_torch(dac.decode(dac.encode(x), x.shape[1]), x)], 1).cpu())
    r = torch.cat(rows).numpy()
    return dict(n_windows=int(len(r)), w2v_bridge_dac_sisdr=float(r[:, 0].mean()),
                w2v_bridge_dac_sisdr_median=float(np.median(r[:, 0])), dac_roundtrip_sisdr=float(r[:, 1].mean()))


def latent_stats_w2v(cfg, data, w2v, device):
    """Same windows and recipe as cache_latents.latent_stats, with the w2v encoder."""
    ds = Windows(data, cfg, "train", train=False, n_fixed=cfg["data"]["stats_windows"], seed=123)
    out = {}
    for k in ("mix", "target"):
        out[k] = channel_stats(w2v.encode, [torch.stack([ds[j][k] for j in range(i, min(len(ds), i + 16))])
                                            .float().to(device) for i in range(0, len(ds), 16)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = load_cfg()
    torch.backends.cuda.matmul.allow_tf32 = True
    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    data = Data(cfg, None)
    w2v, dac = FrozenW2V(a.device), frozen_dac(a.device)
    if (BRIDGE_DIR / "bridge.pt").exists():
        print("bridge exists, skipped training", flush=True)
    else:
        br, st_in, st_out, hist = train_bridge(data, w2v, dac, a.device, a.steps, a.batch)
        torch.save(dict(model=br.state_dict(), stats_in=st_in, stats_out=st_out, w2v_model=W2V_MODEL, layer=12,
                        steps=a.steps, batch=a.batch), BRIDGE_DIR / "bridge.pt")
        with open(BRIDGE_DIR / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
    ck = torch.load(BRIDGE_DIR / "bridge.pt", map_location="cpu", weights_only=False)
    br = Bridge(ck["stats_in"], ck["stats_out"]).to(a.device).eval()
    br.load_state_dict(ck["model"])
    c = ceiling(data, w2v, br, dac, a.device)
    (BRIDGE_DIR / "ceiling.json").write_text(json.dumps(c, indent=2))
    print("ceiling:", json.dumps(c), flush=True)
    sp = ROOT / cfg["paths"]["cache"] / "latent_stats_w2v.pt"
    if not sp.exists():
        torch.save(latent_stats_w2v(cfg, data, w2v, a.device), sp)
        print("wrote", sp, flush=True)


if __name__ == "__main__":
    main()
