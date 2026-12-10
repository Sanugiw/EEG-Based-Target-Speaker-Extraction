"""Option 1: one audio encoder-decoder pair. The talker memory is DAC latents, not an ECAPA embedding.

    python memgen.py              # fine-tune RF_GEN with the DAC-latent memory (resumable) -> checkpoints/.../memgen_best.pt
    python memgen.py --eval       # test stimuli, correct memory: generator / + fixed post-filter, next to the ECAPA
                                  #   generator -> results/switch_tse/v2/test_clean_memgen.md / .json
    python memgen.py --smoke      # a few steps
    python evaluate.py --mode loop --memory dac --gen memgen_best.pt --steps 8 --pf_power 1   # closed loop

Memory: the standardised DAC latents (150 frames, 1024-d) of 3 s of the talker; in the closed loop the last 3 s of
the generator's own output, or of the remainder (mixture - output) after a switch. The generator reads it with an
attentive-statistics pooling (per-frame MLP, attention weights over time, weighted mean and standard deviation,
MLP to the condition size), which replaces the ECAPA projection (c_mlp); a learned null vector replaces the null
embedding for classifier-free guidance. Everything else is RF_GEN's network and is fine-tuned from its weights
(flow loss + the refine step's waveform loss), the pooling from scratch with a higher learning rate.
Training memory: a 3 s window of the target talker that does not overlap the crop, plus up to MG_LEAK_MAX x the
other talker's waveform (an imperfect output), random gain. Condition dropout as before (target = the mixture).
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
from model import FrozenDAC, Generator, LatentNorm, MultiResMel, refine_losses, sample, si_sdr, sinusoid

N = int(C.WIN_S * C.SR)
MEM_N = int(C.MG_MEM_S * C.SR)
BEST, LAST, HIST = (C.CKPT_DIR / f"{C.MG_TAG}_{n}" for n in ("best.pt", "last.pt", "history.json"))


class MemPool(nn.Module):
    """Standardised DAC latents (B, Tm, 1024) -> condition vector (B, d): attentive statistics pooling."""

    def __init__(self, d):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(C.LATENT_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.att = nn.Sequential(nn.Linear(d, d // 4), nn.Tanh(), nn.Linear(d // 4, 1))
        self.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, z):
        h = self.frame(z)
        a = torch.softmax(self.att(h).float(), 1)
        hf = h.float()
        mu = (a * hf).sum(1)
        sd = (a * (hf - mu[:, None]) ** 2).sum(1).clamp_min(1e-5).sqrt()
        return self.out(torch.cat([mu, sd], -1).to(h.dtype))


class MemGenerator(Generator):
    """The generator of model.py with the DAC-latent memory instead of the ECAPA embedding."""

    def __init__(self):
        super().__init__()
        del self.c_mlp, self.null_c
        self.pool = MemPool(C.HIDDEN)
        self.null_p = nn.Parameter(torch.zeros(C.HIDDEN))

    def forward(self, xt, z_mix, t, mem, has_c):
        """xt, z_mix (B, T, D); t (B,); mem (B, Tm, D) standardised memory latents; has_c (B,) -> velocity."""
        T = xt.shape[1]
        p = self.pool(mem)
        p = torch.where(has_c[:, None], p, self.null_p.to(p.dtype).expand_as(p))
        cond = self.t_mlp(sinusoid(t * 1000, 256)) + p
        pos = sinusoid(torch.arange(T, device=xt.device), C.HIDDEN)[None]
        x = self.inp(torch.cat([xt, z_mix], -1)) + pos
        for blk in self.blocks:
            x = blk(x, cond)
        s, b = self.mod_out(F.silu(cond))[:, None].chunk(2, -1)
        return self.out(self.n_out(x) * (1 + s) + b)


def init_from(path):
    gen = MemGenerator()
    sd = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=False)["model"].items()
          if not k.startswith(("c_mlp.", "null_c"))}
    missing, unexpected = gen.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(("pool.", "null_p")) for k in missing), (missing, unexpected)
    return gen


def load_memgen(path=None, device="cpu"):
    path = path or BEST
    ck = torch.load(path, map_location="cpu", weights_only=False)
    gen = MemGenerator()
    gen.load_state_dict(ck["model"])
    print(f"[ckpt] {path.name}: epoch {ck.get('epoch', '?')}, val SI-SDR {ck.get('best', float('nan')):+.2f} dB")
    return gen.to(device).eval()


class MemCrops(Dataset):
    """Random 4 s crops: mix, target, other (N,), mem (MEM_N,) waveform of the target talker's memory, has_c."""

    def __init__(self, audio, mixes, length, train=True, seed=C.SEED):
        self.audio, self.mixes, self.length, self.train = audio, mixes, length, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = self.rng if self.train else np.random.default_rng(C.SEED + i)
        x = self.audio.wav[self.mixes[rng.integers(len(self.mixes))]]
        L = x.shape[1]
        s, tgt = int(rng.integers(0, L - N)), int(rng.integers(2))
        mix, target, other = x[0, s:s + N] + x[1, s:s + N], x[tgt, s:s + N], x[1 - tgt, s:s + N]
        left, right = max(0, s - MEM_N + 1), max(0, L - MEM_N - (s + N) + 1)     # memory starts before / after
        e = int(rng.integers(left)) if rng.random() < left / max(left + right, 1) else s + N + int(rng.integers(right))
        mem = x[tgt, e:e + MEM_N].copy()
        if self.train:
            mem = mem + rng.uniform(0, C.MG_LEAK_MAX) * x[1 - tgt, e:e + MEM_N]
            mem = mem * 10 ** (rng.uniform(-C.GAIN_DB, C.GAIN_DB) / 20)
            g = 10 ** (rng.uniform(-C.GAIN_DB, C.GAIN_DB) / 20)
            mix, target, other = mix * g, target * g, other * g
        has_c = not (self.train and rng.random() < C.P_DROP)
        if not has_c:
            target = mix
        f = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        return dict(mix=f(mix), target=f(target), other=f(other), mem=f(mem), has_c=torch.tensor(has_c))


@torch.no_grad()
def validate(gen, dac, norm, loader, device, steps=C.RF_STEPS):
    from pystoi import stoi
    gen.eval()
    sis, acc, mix_sis, stois = [], [], [], []
    g = torch.Generator(device=device).manual_seed(C.SEED)
    for b in loader:
        mix, tgt, oth, mem = (b[k].to(device) for k in ("mix", "target", "other", "mem"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, norm(dac.encode(mix)), norm(dac.encode(mem)), 1.0, steps=steps, generator=g)
        y = dac.decode(norm.inverse(x.float()), mix.shape[-1])
        s_t, s_o = si_sdr(y, tgt), si_sdr(y, oth)
        sis.append(s_t.cpu()); acc.append((s_t > s_o).float().cpu()); mix_sis.append(si_sdr(mix, tgt).cpu())
        yn, tn = y.float().cpu().numpy(), tgt.float().cpu().numpy()
        stois += [stoi(tn[k], yn[k], C.SR) for k in range(len(yn))]
    gen.train()
    sis, acc, mix_sis = torch.cat(sis), torch.cat(acc), torch.cat(mix_sis)
    return dict(si_sdr=float(sis.mean()), si_sdri=float((sis - mix_sis).mean()), acc=float(acc.mean()),
                stoi=float(np.mean(stois)))


def train(device, smoke=False):
    torch.manual_seed(C.SEED + 2)
    audio = Audio(("train", "val"))
    steps = 3 if smoke else C.MG_STEPS
    tr = DataLoader(MemCrops(audio, audio.split("train"), steps * C.BATCH_SIZE, seed=C.SEED + 2), C.BATCH_SIZE,
                    num_workers=4, drop_last=True, persistent_workers=True)
    va = DataLoader(MemCrops(audio, audio.split("val"), 8 if smoke else C.N_VAL_CROPS, train=False), C.BATCH_SIZE,
                    num_workers=0)
    dac, norm, mel = FrozenDAC(device), LatentNorm().to(device), MultiResMel().to(device)
    resume = LAST.exists() and not smoke
    gen = (MemGenerator() if resume else init_from(C.CKPT_DIR / C.MG_INIT)).to(device)
    new = [p for n, p in gen.named_parameters() if n.startswith(("pool.", "null_p"))]
    old = [p for n, p in gen.named_parameters() if not n.startswith(("pool.", "null_p"))]
    opt = torch.optim.AdamW([dict(params=new, lr=C.MG_LR_NEW), dict(params=old, lr=C.MG_LR_OLD)],
                            weight_decay=C.WEIGHT_DECAY)
    if resume:
        ck = torch.load(LAST, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, best, bad, hist = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed: epoch {epoch}, best val SI-SDR {best:+.2f} dB")
    else:
        rec = dict(epoch=0, **validate(gen, dac, norm, va, device))
        epoch, best, bad, hist = 0, -99.0, 0, [rec]
        print("start (pooling untrained)  " + "  ".join(f"{k} {v:.4g}" for k, v in rec.items() if k != "epoch"),
              flush=True)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    max_ep = 1 if smoke else C.MG_EPOCHS
    while epoch < max_ep and bad < C.MG_PATIENCE:
        t0, fl, wl = time.time(), [], []
        for b in tr:
            mix, tgt, mem, has_c = (b[k].to(device, non_blocking=True) for k in ("mix", "target", "mem", "has_c"))
            with torch.no_grad():
                z_mix, z_tgt = norm(dac.encode(torch.cat([mix, tgt]))).chunk(2)
                z_mem = norm(dac.encode(mem))
            flow, wave = refine_losses(gen, dac, norm, mel, z_mix, z_tgt, tgt, z_mem, has_c)
            loss = flow + C.REFINE_W * wave
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), C.GRAD_CLIP)
            opt.step()
            fl.append(flow.item()); wl.append(wave.item())
        epoch += 1
        rec = dict(epoch=epoch, flow=float(np.mean(fl)), wave=float(np.mean(wl)), sec=time.time() - t0)
        if epoch % C.EVAL_EVERY == 0 or smoke:
            rec.update(validate(gen, dac, norm, va, device))
            if rec["si_sdr"] > best:
                best, bad = rec["si_sdr"], 0
                if not smoke:
                    torch.save(dict(model=gen.state_dict(), epoch=epoch, best=best), BEST)
            else:
                bad += 1
        hist.append(rec)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        if smoke:
            continue
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, bad=bad, history=hist),
                   LAST)
        HIST.write_text(json.dumps(hist, indent=1))
    print(f"done: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {BEST}")


@torch.no_grad()
def evaluate(device, max_stimuli=None):
    """Test stimuli, correct memory (the clean 3 s window used by the ECAPA test: nearest non-overlapping)."""
    from evaluate import score, summary, to8k
    from model import postfilter
    from refiner import mem_wave, windows
    gen = load_memgen(BEST, device)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    audio = Audio(("test",))
    audio.items = [i for i in audio.items if i[0] in audio.split("test")[:max_stimuli]]
    items = windows(audio, "test", 1, None)                       # (mix_file, start, target, memory window index)
    g = torch.Generator(device=device).manual_seed(C.SEED)
    rows = []
    for i in range(0, len(items), 16):
        chunk = items[i:i + 16]
        x = np.stack([audio.wav[m][:, a:a + N] for m, a, _, _ in chunk])
        tg = np.array([t for _, _, t, _ in chunk])
        mem = np.stack([mem_wave(audio, m, t, k) for m, _, t, k in chunk])
        mix = torch.from_numpy(x[:, 0] + x[:, 1]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = sample(gen, norm(dac.encode(mix)), norm(dac.encode(torch.from_numpy(mem).to(device))), C.RF_W,
                       steps=C.RF_STEPS, generator=g)
        y = dac.decode(norm.inverse(z.float()), N)
        outs = dict(gen=y.float().cpu().numpy(), pf1=postfilter(y.float(), mix.float(), 1.0).cpu().numpy())
        for j in range(len(chunk)):
            t8, o8, m8 = (to8k(v) for v in (x[j, tg[j]], x[j, 1 - tg[j]], x[j, 0] + x[j, 1]))
            r = score(m8, t8, None, "mix")
            for name, v in outs.items():
                r.update(score(to8k(v[j]), t8, o8, name))
            rows.append(r)
        print(f"  {i + len(chunk)}/{len(items)} windows", flush=True)
    s = summary(rows, ["gen", "pf1"])
    ref = json.loads((C.OUT_DIR / "test_clean_refine_best.json").read_text())
    ec = {"gen": ref.get("w=1, steps=8, pf=none"), "pf1": ref.get("w=1, steps=8, pf=1")}
    md = [f"## One encoder-decoder pair: DAC-latent memory (test stimuli, correct memory, {s['n']} windows)", "",
          f"Mixture: SI-SDR {s['mixture']['si_sdr']:+.2f} dB, STOI {s['mixture']['stoi']:.3f}, PESQ "
          f"{s['mixture']['pesq']:.2f}. 8 Euler steps, w = 1.", "",
          "| Memory | Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Correct talker |", "|---|---|---|---|---|---|---|"]
    for k, name in (("gen", "generator"), ("pf1", "+ fixed post-filter (power 1)")):
        for mem_name, v in (("DAC latents (new)", s[k]), ("ECAPA (refine_best.pt)", ec[k])):
            if v:
                md.append(f"| {mem_name} | {name} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | "
                          f"{v['pesq']:.2f} | {100 * v['acc']:.1f} % |")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / f"test_clean_{C.MG_TAG}.json").write_text(json.dumps(dict(dac=s, ecapa=ec), indent=1), encoding="utf-8")
    (C.OUT_DIR / f"test_clean_{C.MG_TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_stimuli", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    evaluate(a.device, a.max_stimuli) if a.eval else train(a.device, a.smoke)
