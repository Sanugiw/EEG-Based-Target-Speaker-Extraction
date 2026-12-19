"""Generator training: one audio encoder-decoder pair (DAC), the talker memory is DAC latents.

    python memgen.py              # train (resumable) -> checkpoints/switch_tse/v2/memgen_best.pt
    python memgen.py --eval       # test stimuli, correct memory: generator / + fixed post-filter
                                  #   -> results/switch_tse/v2/test_clean_memgen.md / .json
    python memgen.py --smoke      # a few steps

Memory: the standardised DAC latents (150 frames, 1024-d) of 3 s of the talker; in the closed loop the last 3 s of
the generator's own output, or of the remainder (mixture - output) after a switch. The generator (model.py) reads it
with an attentive-statistics pooling (MemPool); a learned null vector replaces it for classifier-free guidance.
Loss: flow matching + the waveform loss through the frozen DAC decoder (model.refine_losses).
Start: MG_INIT (default memgen_best.pt) if it exists, so a rerun fine-tunes the current generator further (pooling at
MG_LR_NEW, the rest at MG_LR_OLD; memgen_best.pt is replaced only by a better validation score); without it every
weight is new and trained at MG_LR_NEW. (memgen_best.pt itself was fine-tuned from the first generator, whose memory
was a speaker embedding; that code and checkpoint were removed on 2026-12-11.)
Training memory: a 3 s window of the target talker that does not overlap the crop, plus up to MG_LEAK_MAX x the
other talker's waveform (an imperfect output), random gain. Condition dropout P_DROP (target = the mixture).
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config as C
from data import Audio
from model import FrozenDAC, Generator, LatentNorm, MultiResMel, load_generator, refine_losses, sample, si_sdr

N = int(C.WIN_S * C.SR)
MEM_N = int(C.MG_MEM_S * C.SR)
BEST, LAST, HIST = (C.CKPT_DIR / f"{C.MG_TAG}_{n}" for n in ("best.pt", "last.pt", "history.json"))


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
    gen = Generator()
    init = C.CKPT_DIR / C.MG_INIT if C.MG_INIT else None
    warm = not resume and init is not None and init.exists()
    if warm:
        gen.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["model"])
        print(f"warm start from {init.name}")
    gen = gen.to(device)
    is_new = lambda n: n.startswith(("pool.", "null_p")) or not (warm or resume)
    new = [p for n, p in gen.named_parameters() if is_new(n)]
    old = [p for n, p in gen.named_parameters() if not is_new(n)]
    opt = torch.optim.AdamW([dict(params=new, lr=C.MG_LR_NEW), dict(params=old, lr=C.MG_LR_OLD)],
                            weight_decay=C.WEIGHT_DECAY)
    if resume:
        ck = torch.load(LAST, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, best, bad, hist = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        print(f"resumed: epoch {epoch}, best val SI-SDR {best:+.2f} dB")
    else:
        rec = dict(epoch=0, **validate(gen, dac, norm, va, device))
        rec["score"] = rec["si_sdr"] + C.MG_SCORE_STOI * rec["stoi"]
        epoch, best, bad, hist = 0, (rec["score"] if warm else -99.0), 0, [rec]
        print("start  " + "  ".join(f"{k} {v:.4g}" for k, v in rec.items() if k != "epoch"),
              flush=True)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    max_ep = 1 if smoke else C.MG_EPOCHS
    ema = {k: v.detach().clone() for k, v in gen.state_dict().items()} if C.MG_EMA else None
    if resume and ema is not None and "ema" in ck:
        ema = ck["ema"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(s / max(max_ep * steps, 1), 1)))) if C.MG_COSINE else 1.0)
    if resume and "sched" in ck:
        sched.load_state_dict(ck["sched"])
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
            opt.step(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for k, v in gen.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].lerp_(v, 1 - C.MG_EMA)
                        else:
                            ema[k].copy_(v)
            fl.append(flow.item()); wl.append(wave.item())
        epoch += 1
        rec = dict(epoch=epoch, flow=float(np.mean(fl)), wave=float(np.mean(wl)), sec=time.time() - t0)
        if epoch % C.EVAL_EVERY == 0 or smoke:
            if ema is not None:                                   # validate (and save) the EMA weights
                live = {k: v.detach().clone() for k, v in gen.state_dict().items()}
                gen.load_state_dict(ema)
            rec.update(validate(gen, dac, norm, va, device))
            score = rec["si_sdr"] + C.MG_SCORE_STOI * rec["stoi"]
            rec["score"] = score
            if score > best:
                best, bad = score, 0
                if not smoke:
                    torch.save(dict(model=gen.state_dict(), epoch=epoch, best=best), BEST)
            else:
                bad += 1
            if ema is not None:
                gen.load_state_dict(live)
        hist.append(rec)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        if smoke:
            continue
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ema=ema, epoch=epoch, best=best, bad=bad, history=hist),
                   LAST)
        HIST.write_text(json.dumps(hist, indent=1))
    print(f"done: epoch {epoch}, best val SI-SDR {best:+.2f} dB -> {BEST}")


@torch.no_grad()
def evaluate(device, max_stimuli=None):
    """Test stimuli, correct memory (the nearest 3 s window of the target talker that does not overlap)."""
    from evaluate import score, summary, to8k
    from model import postfilter
    from refiner import mem_wave, windows
    gen = load_generator(BEST, device)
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
    md = [f"## Generator, DAC-latent memory (test stimuli, correct memory, {s['n']} windows)", "",
          f"Mixture: SI-SDR {s['mixture']['si_sdr']:+.2f} dB, STOI {s['mixture']['stoi']:.3f}, PESQ "
          f"{s['mixture']['pesq']:.2f}. {C.RF_STEPS} Euler steps, w = {C.RF_W:g}.", "",
          "| Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Correct talker |", "|---|---|---|---|---|---|"]
    for k, name in (("gen", "generator"), ("pf1", "+ fixed post-filter (power 1)")):
        v = s[k]
        md.append(f"| {name} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | {v['pesq']:.2f} | "
                  f"{100 * v['acc']:.1f} % |")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / f"test_clean_{C.MG_TAG}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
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
