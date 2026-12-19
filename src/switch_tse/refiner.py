"""Learned refiner: replaces the fixed mask post-filter after the generator (SI-SDR first).

    python refiner.py --cache      # generator outputs (RF_GEN, DAC-latent memory) for 4 s windows every 2 s of the
                                   #   train / val stimuli + the pooled memory vector -> cache/.../refiner_dac_*.npz
    python refiner.py              # train (resumable, early stopping on val SI-SDR) -> checkpoints/.../refiner_dac_best.pt
    python refiner.py --eval       # test stimuli, correct memory: generator / fixed post-filter / refiner
                                   #   -> results/switch_tse/v2/test_clean_refiner_dac.md / .json
    python refiner.py --smoke      # tiny cache + a few steps

The fixed post-filter applies mask |E| / (|E| + |X - E|) (E = generator output, X = mixture) to the mixture's STFT.
The refiner learns that mask instead: input per time-frequency bin = log |X|, log |E|, log |X - E| (minus the
utterance mean of log |X|), the fixed mask, and the phase difference of E and X (cos, sin); RF_CH channels through
residual 3x3 convolutions with growing dilation in frequency and time, each FiLM-conditioned on the talker memory
(the generator's pooled DAC-latent memory vector, C.HIDDEN-d);
output = a complex correction added to the fixed mask (zero at the start, so training starts at the fixed
post-filter). Output = mask x mixture STFT -> iSTFT. Loss: -SI-SDR against the target talker (16 kHz).
Only the attended talker comes out; nothing else is extracted or gated. The generator stays as it is.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config as C
from data import Audio
from memgen import MEM_N
from model import FrozenDAC, LatentNorm, load_generator, sample, si_sdr

N = int(C.WIN_S * C.SR)
CACHE = {s: C.CACHE_DIR / f"{C.RF_CACHE}_{s}.npz" for s in ("train", "val", "smoke")}
BEST, LAST, HIST = (C.CKPT_DIR / f"{C.RF_TAG}_{n}" for n in ("best.pt", "last.pt", "history.json"))


# ================================================================ perceptual loss (RF_LOSS=perc): PESQ / STOI proxies
_BANDS = {}


def _stoi_bands(device):
    """15 one-third-octave band matrix (150 Hz ... ), STFT 512 at 16 kHz -> (15, 257)."""
    if device not in _BANDS:
        f = torch.linspace(0, C.SR / 2, 257)
        cf = 150 * 2 ** (torch.arange(15) / 3)
        lo, hi = cf / 2 ** (1 / 6), cf * 2 ** (1 / 6)
        _BANDS[device] = ((f[None] >= lo[:, None]) & (f[None] < hi[:, None])).float().to(device)
    return _BANDS[device]


def stoi_loss(y, t, seg=30, beta=-15.0):
    """1 - differentiable STOI (short-time objective intelligibility, 16 kHz, no silence removal)."""
    w = torch.hann_window(512, device=y.device)
    ey, et = (torch.stft(v.float(), 512, 256, window=w, return_complex=True).abs() ** 2 for v in (y, t))
    B = _stoi_bands(y.device)
    ey, et = (torch.sqrt(torch.einsum("kf,bft->bkt", B, e) + 1e-9) for e in (ey, et))
    ey, et = (e.unfold(2, seg, 1) for e in (ey, et))              # (B, 15, S, 30)
    ey = ey * (et.norm(dim=-1, keepdim=True) / (ey.norm(dim=-1, keepdim=True) + 1e-9))
    ey = torch.minimum(ey, et * (1 + 10 ** (-beta / 20)))
    ey, et = ey - ey.mean(-1, keepdim=True), et - et.mean(-1, keepdim=True)
    d = (ey * et).sum(-1) / (ey.norm(dim=-1) * et.norm(dim=-1) + 1e-9)
    return 1 - d.mean((1, 2))


def spec_loss(y, t):
    """Power-compressed complex spectrum + multi-resolution log-Mel L1 (the PESQ-relevant spectral fidelity)."""
    import torchaudio
    Y, T = stft(y.float()), stft(t.float())
    c = 0.3
    my, mt = Y.abs() + 1e-8, T.abs() + 1e-8
    comp = (my ** c - mt ** c).abs().mean((1, 2)) + 0.5 * ((my ** c * Y / my) - (mt ** c * T / mt)).abs().mean((1, 2))
    mel = 0.0
    for nfft, nm in C.REFINE_MEL:
        m = torchaudio.transforms.MelSpectrogram(C.SR, nfft, nfft, nfft // 4, n_mels=nm).to(y.device)
        mel = mel + (torch.log(m(y.float()) + 1e-5) - torch.log(m(t.float()) + 1e-5)).abs().mean((1, 2))
    return comp, mel / len(C.REFINE_MEL)


def refiner_loss(y, t):
    """-> (loss per item, dict of parts). RF_LOSS=sisdr is the original objective."""
    s = si_sdr(y, t).clamp(max=40)
    if C.RF_LOSS != "perc":
        return -s, {}
    st, (comp, mel) = stoi_loss(y, t), spec_loss(y, t)
    loss = C.RF_W_SISDR * (-s) + C.RF_W_STOI * st + C.RF_W_COMP * comp + C.RF_W_MEL * mel
    return loss, dict(sisdr=s.mean().item(), stoi=(1 - st).mean().item(), comp=comp.mean().item(), mel=mel.mean().item())


def stft(x):
    return torch.stft(x, C.PF_NFFT, C.PF_HOP, window=torch.hann_window(C.PF_NFFT, device=x.device), return_complex=True)


def istft(X, n):
    return torch.istft(X, C.PF_NFFT, C.PF_HOP, window=torch.hann_window(C.PF_NFFT, device=X.device), length=n)


class Block(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, dilation=dil, padding=dil)
        self.norm = nn.GroupNorm(8, ch)
        self.film = nn.Linear(C.HIDDEN, 2 * ch)
        self.act = nn.PReLU(ch)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        g, b = self.film(c)[:, :, None, None].chunk(2, 1)
        return x + self.act(self.norm(self.conv(x)) * (1 + g) + b)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv2d(6, C.RF_CH, 3, padding=1)
        self.blocks = nn.ModuleList(Block(C.RF_CH, d) for d in C.RF_DIL)
        self.out = nn.Conv2d(C.RF_CH, 2, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, mix, est, c):
        """mix, est (B, N) 16 kHz; c (B, C.HIDDEN) pooled memory vector -> refined estimate (B, N)."""
        X, E = stft(mix.float()), stft(est.float())
        R = X - E
        ax, ae, ar = X.abs(), E.abs(), R.abs()
        m1 = ae / (ae + ar + 1e-8)
        lx, le, lr = (torch.log(a + 1e-5) for a in (ax, ae, ar))
        mu = lx.mean((1, 2), keepdim=True)
        ph = E * X.conj() / (ae * ax + 1e-8)
        f = torch.stack([lx - mu, le - mu, lr - mu, m1, ph.real, ph.imag], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.inp(f)
            for b in self.blocks:
                h = b(h, c)
            d = self.out(h).float()
        M = torch.complex(m1 + d[:, 0], d[:, 1])
        return istft(M * X, mix.shape[-1])


# ================================================================ cache of generator outputs
def windows(audio, split, variants, rng):
    """[(mix_file, start_sample, target, memory_index)]: 4 s windows every 2 s, both talkers. Memory: a 3 s window
    (on a 0.5 s grid) of the same talker that does not overlap the window (random for training, nearest otherwise)."""
    out = []
    for m in audio.split(split):
        L = audio.wav[m].shape[1] / C.SR
        starts = np.arange(int((L - C.MG_MEM_S) / C.MEM_HOP_S) + 1) * C.MEM_HOP_S
        for s in np.arange(0, audio.wav[m].shape[1] / C.SR - C.WIN_S + 1e-6, 2.0):
            ok = np.flatnonzero((starts + C.MG_MEM_S <= s) | (starts >= s + C.WIN_S))
            for tgt in (0, 1):
                for v in range(variants):
                    k = int(rng.choice(ok)) if rng is not None else \
                        int(ok[np.argmin(np.abs(starts[ok] + C.MG_MEM_S / 2 - (s + C.WIN_S / 2)))])
                    out.append((m, int(s * C.SR), tgt, k))
    return out


def mem_wave(audio, m, t, k):
    a = int(k * C.MEM_HOP_S * C.SR)
    return audio.wav[m][t, a:a + MEM_N]


@torch.no_grad()
def generate(items, audio, gen, dac, norm, device, seed=C.SEED, batch=16):
    """-> generator outputs (n, N) float16 and the pooled memory vectors (n, C.HIDDEN) float16."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    est, pool = np.zeros((len(items), N), np.float16), np.zeros((len(items), C.HIDDEN), np.float16)
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        mix = torch.from_numpy(np.stack([audio.wav[m][0, a:a + N] + audio.wav[m][1, a:a + N] for m, a, _, _ in chunk]))
        mem = torch.from_numpy(np.stack([mem_wave(audio, m, t, k) for m, _, t, k in chunk]))
        mix, mem = mix.to(device), mem.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_mem = norm(dac.encode(mem))
            x = sample(gen, norm(dac.encode(mix)), z_mem, C.RF_W, steps=C.RF_STEPS, generator=g)
            pool[i:i + len(chunk)] = gen.pool(z_mem).float().cpu().numpy().astype(np.float16)
        est[i:i + len(chunk)] = dac.decode(norm.inverse(x.float()), N).cpu().numpy().astype(np.float16)
        if (i // batch) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(items)} windows", flush=True)
    return est, pool


def build_cache(device, smoke=False):
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, device)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    audio = Audio(("train", "val"))
    rng = np.random.default_rng(C.SEED)
    for split, variants, path in (("train", C.RF_VARIANTS, CACHE["train"]), ("val", 1, CACHE["val"])):
        if smoke:
            split, path = "val", CACHE["smoke"]
        items = windows(audio, split, variants, rng if split == "train" else None)
        if smoke:
            items = items[:32]
        if path.exists():
            print(f"{path.name}: exists, skipped"); continue
        print(f"{split}: {len(items)} windows")
        est, pool = generate(items, audio, gen, dac, norm, device)
        np.savez(path, est=est, pool=pool, mix_file=np.array([i[0] for i in items]),
                 meta=np.array([i[1:] for i in items], np.int64))
        print(f"-> {path} ({est.nbytes / 1e6:.0f} MB)")
        if smoke:
            break


class Windows(Dataset):
    def __init__(self, path, audio, train, length=None):
        z = np.load(path)
        self.est, self.pool, self.files, self.meta = z["est"], z["pool"], z["mix_file"], z["meta"]
        self.audio, self.train = audio, train
        self.length = length or len(self.est)
        self.rng = np.random.default_rng(C.SEED)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        j = int(self.rng.integers(len(self.est))) if self.train else i
        m, (a, tgt, k) = str(self.files[j]), self.meta[j]
        x = self.audio.wav[m][:, a:a + N]
        est = self.est[j].astype(np.float32)
        if self.train and self.rng.random() < C.RF_DEGRADE_P:
            est = est + self.rng.uniform(0, C.RF_DEGRADE_MAX) * x[1 - tgt]
        f = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        return dict(mix=f(x[0] + x[1]), est=f(est), tgt=f(x[tgt]), oth=f(x[1 - tgt]),
                    c=f(self.pool[j]))


@torch.no_grad()
def validate(net, loader, device):
    net.eval()
    r, p, g, vl, vs = [], [], [], [], []
    for b in loader:
        mix, est, tgt, c = (b[k].to(device) for k in ("mix", "est", "tgt", "c"))
        y = net(mix, est, c)
        vl.append(refiner_loss(y, tgt)[0]); vs.append(1 - stoi_loss(y, tgt))
        r.append(si_sdr(y, tgt)); g.append(si_sdr(est, tgt))
        p.append(si_sdr(Refiner.fixed(mix, est), tgt))
    net.train()
    cat = lambda v: torch.cat(v).clamp(-30, 30).mean().item()
    return dict(refiner=cat(r), fixed_pf=cat(p), gen=cat(g), loss=torch.cat(vl).mean().item(), stoi_proxy=torch.cat(vs).mean().item())


def _fixed(mix, est):
    X, E = stft(mix.float()), stft(est.float())
    a, b = E.abs(), (X - E).abs()
    return istft(a / (a + b + 1e-8) * X, mix.shape[-1])


Refiner.fixed = staticmethod(_fixed)


def train(device, smoke=False):
    torch.manual_seed(C.SEED)
    audio = Audio(("train", "val"))
    tr_path, va_path = (CACHE["smoke"], CACHE["smoke"]) if smoke else (CACHE["train"], CACHE["val"])
    steps = 5 if smoke else C.RF_STEPS_PER_EPOCH
    tr = DataLoader(Windows(tr_path, audio, True, steps * C.RF_BATCH), batch_size=C.RF_BATCH, num_workers=0)
    va = DataLoader(Windows(va_path, audio, False), batch_size=16, num_workers=0)
    net = Refiner().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=C.RF_LR, weight_decay=C.RF_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C.RF_EPOCHS * steps)
    hist, best, bad, ep0 = [], -1e9, 0, 0
    if LAST.exists() and not smoke:
        ck = torch.load(LAST, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, bad, ep0 = ck["hist"], ck["best"], ck["bad"], ck["epoch"]
        print(f"resumed at epoch {ep0} (best score {best:+.3f})")
    if ep0 and (bad >= C.RF_PATIENCE or ep0 >= C.RF_EPOCHS):
        print("already finished"); return
    if not hist:
        v = validate(net, va, device)
        print(f"start  val SI-SDR: generator {v['gen']:+.2f}  fixed post-filter {v['fixed_pf']:+.2f}  "
              f"refiner {v['refiner']:+.2f} dB", flush=True)
        hist.append(dict(epoch=0, **v))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for ep in range(ep0 + 1, (2 if smoke else C.RF_EPOCHS) + 1):
        t0, tot = time.time(), 0.0
        for b in tr:
            mix, est, tgt, c = (b[k].to(device, non_blocking=True) for k in ("mix", "est", "tgt", "c"))
            loss = refiner_loss(net(mix, est, c), tgt)[0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item()
        v = validate(net, va, device)
        rec = dict(epoch=ep, train_si_sdr=-tot / steps, sec=time.time() - t0, **v)
        hist.append(rec)
        score = -v["loss"] if C.RF_LOSS == "perc" else v["refiner"]       # selection: val objective
        better = score > best
        best, bad = (score, 0) if better else (best, bad + 1)
        print(f"epoch {ep}  train {rec['train_si_sdr']:+.2f}  val refiner {v['refiner']:+.2f} (fixed "
              f"{v['fixed_pf']:+.2f}, generator {v['gen']:+.2f}) dB  STOI-proxy {v['stoi_proxy']:.3f}  val loss {v['loss']:.3f}  {rec['sec']:.0f} s" + ("  *" if better else ""),
              flush=True)
        if smoke:
            continue
        if better:
            torch.save(dict(model=net.state_dict(), epoch=ep, val=v["refiner"]), BEST)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist,
                        best=best, bad=bad, epoch=ep), LAST)
        HIST.write_text(json.dumps(hist, indent=1))
        if bad >= C.RF_PATIENCE:
            break
    print(f"done: best score {best:+.3f} -> {BEST}")


def load_refiner(device, path=None):
    ck = torch.load(path or BEST, map_location="cpu", weights_only=False)
    net = Refiner()
    net.load_state_dict(ck["model"])
    print(f"[ckpt] refiner: epoch {ck['epoch']}, val SI-SDR {ck['val']:+.2f} dB")
    return net.to(device).eval()


def evaluate(device, max_stimuli=None, batch_size=16):
    """Test stimuli with a correct memory (as evaluate.py --mode clean): generator, fixed post-filter, refiner; and
    the refiner given the OTHER talker's memory (it must follow the memory, not pick a talker by itself)."""
    from evaluate import score, summary, to8k
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, device)
    dac, norm, net = FrozenDAC(device), LatentNorm().to(device), load_refiner(device)
    audio = Audio(("test",))
    audio.items = [i for i in audio.items if i[0] in audio.split("test")[:max_stimuli]]
    items = windows(audio, "test", 1, None)
    est, pool = generate(items, audio, gen, dac, norm, device, batch=batch_size)
    rows = []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            x = np.stack([audio.wav[m][:, a:a + N] for m, a, _, _ in chunk])
            tg = np.array([t for _, _, t, _ in chunk])
            mix = torch.from_numpy(x[:, 0] + x[:, 1]).to(device)
            e = torch.from_numpy(est[i:i + len(chunk)].astype(np.float32)).to(device)
            c = torch.from_numpy(pool[i:i + len(chunk)].astype(np.float32)).to(device)
            outs = dict(gen=e, pf1=Refiner.fixed(mix, e), refiner=net(mix, e, c))
            outs = {k: v.float().cpu().numpy() for k, v in outs.items()}
            for j in range(len(chunk)):
                t8, o8, m8 = (to8k(v) for v in (x[j, tg[j]], x[j, 1 - tg[j]], x[j, 0] + x[j, 1]))
                r = score(m8, t8, None, "mix")
                for name, y in outs.items():
                    r.update(score(to8k(y[j]), t8, o8, name))
                rows.append(r)
            print(f"  scored {i + len(chunk)}/{len(items)}", flush=True)
    s = summary(rows, ["gen", "pf1", "refiner"])
    s["loudness_normalized"] = C.NORMALIZE
    s["batch_size"] = batch_size
    names = dict(gen="generator (8 steps, w = 1)", pf1="+ fixed post-filter (power 1)", refiner="+ learned refiner")
    md = [f"## Learned refiner, correct memory (test stimuli, 4 s windows every 2 s, both talkers; {s['n']} windows)",
          "", f"Mixture: SI-SDR {s['mixture']['si_sdr']:+.2f} dB, STOI {s['mixture']['stoi']:.3f}, PESQ "
          f"{s['mixture']['pesq']:.2f}.", "", "| Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Correct talker |",
          "|---|---|---|---|---|---|"]
    md += [f"| {names[k]} | {s[k]['si_sdr']:+.2f} | {s[k]['si_sdri']:+.2f} | {s[k]['stoi']:.3f} | {s[k]['pesq']:.2f} | "
           f"{100 * s[k]['acc']:.1f} % |" for k in names]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / f"test_clean_{C.RF_TAG}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (C.OUT_DIR / f"test_clean_{C.RF_TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_stimuli", type=int)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.eval_batch_size < 1:
        ap.error("--eval-batch-size must be positive")
    if a.cache:
        build_cache(a.device, a.smoke)
    elif a.eval:
        evaluate(a.device, a.max_stimuli, a.eval_batch_size)
    else:
        train(a.device, a.smoke)
