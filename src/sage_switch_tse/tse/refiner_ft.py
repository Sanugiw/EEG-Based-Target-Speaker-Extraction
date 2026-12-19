"""Refiner fine-tuned on closed-loop-like memories: half correct, half WRONG (the memory is the other talker).

switch_tse trains the refiner with a correct memory only; in the closed loop the memory is wrong about half the time (memory accuracy
~50 %), where it costs ~-20 dB. Here the refiner starts from refiner_dac_best.pt and is fine-tuned (small lr) on generator outputs made
with a correct memory (the existing cache) and with the OTHER talker's memory (new cache), target = the attended talker either way.
The generator, detector and EEG side are untouched.
    python refiner_ft.py --cache          # wrong-memory generator outputs, train + val -> cache/tse/refiner_wrong_*.npz
    python refiner_ft.py                  # fine-tune -> checkpoints/tse/refiner_ft_best.pt
    python refiner_ft.py --apply          # refine the saved closed-loop streams (val_loop.py) -> cache/tse/loop_<split>_ft.npz
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.dont_write_bytecode = True
import config as C
import refiner as R
from data import Audio
from model import FrozenDAC, LatentNorm, load_generator, si_sdr

WRONG = {s: C.CACHE_DIR / f"refiner_wrong_{s}.npz" for s in ("train", "val")}
BEST = C.CKPT_DIR / "refiner_ft_best.pt"
RIGHT = R.CACHE                                         # switch_tse's correct-memory caches (copied into this folder's cache)
LR_FT, EPOCHS, STEPS, PATIENCE = 1e-4, 10, 300, 3


def build_wrong(device):
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, device)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    audio = Audio(("train", "val"))
    rng = np.random.default_rng(C.SEED)
    for split in ("train", "val"):
        items = R.windows(audio, split, 1, rng if split == "train" else None)            # (file, start, target, memory idx)
        mem_items = [(m, a, 1 - t, k) for m, a, t, k in items]                           # memory = the OTHER talker
        print(f"{split}: {len(items)} wrong-memory windows", flush=True)
        est, pool = R.generate(mem_items, audio, gen, dac, norm, device)
        np.savez(WRONG[split], est=est, pool=pool, mix_file=np.array([i[0] for i in items]),
                 meta=np.array([i[1:] for i in items], np.int64))                        # meta keeps the TRUE target


class Mix(Dataset):
    """p_wrong of the items are wrong-memory ones (validation: every item once from each cache)."""

    def __init__(self, right, wrong, audio, train, length, p_wrong=0.5):
        self.sets = (R.Windows(right, audio, train), R.Windows(wrong, audio, train))
        self.length, self.train, self.p = length, train, p_wrong
        self.rng = np.random.default_rng(C.SEED + 1)

    def __len__(self):
        return self.length if self.train else len(self.sets[0]) + len(self.sets[1])

    def __getitem__(self, i):
        if self.train:
            return self.sets[int(self.rng.random() < self.p)][0]
        n0 = len(self.sets[0])
        return self.sets[0][i] if i < n0 else self.sets[1][i - n0]


@torch.no_grad()
def validate(net, loader, device):
    """Dataset order = every correct-memory item, then every wrong-memory item."""
    net.eval()
    v = []
    for b in loader:
        mix, est, tgt, c = (b[k].to(device) for k in ("mix", "est", "tgt", "c"))
        v.append(si_sdr(net(mix, est, c), tgt).clamp(-30, 30).cpu())
    net.train()
    v = torch.cat(v)
    n0 = len(loader.dataset.sets[0])
    return dict(all=v.mean().item(), right=v[:n0].mean().item(), wrong=v[n0:].mean().item())


def train(device):
    torch.manual_seed(C.SEED)
    audio = Audio(("train", "val"))
    tr = DataLoader(Mix(RIGHT["train"], WRONG["train"], audio, True, STEPS * C.RF_BATCH), batch_size=C.RF_BATCH, num_workers=0)
    va = DataLoader(Mix(RIGHT["val"], WRONG["val"], audio, False, 0), batch_size=16, num_workers=0)
    net = R.load_refiner(device, R.BEST).train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR_FT, weight_decay=C.RF_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    v = validate(net, va, device)
    print(f"start (pretrained refiner): val SI-SDR  correct memory {v['right']:+.2f}  WRONG memory {v['wrong']:+.2f}  "
          f"50/50 {v['all']:+.2f} dB", flush=True)
    best, bad, hist = v["all"], 0, [dict(epoch=0, **v)]
    torch.save(dict(model=net.state_dict(), epoch=0, val=best), BEST)
    for ep in range(1, EPOCHS + 1):
        t0, tot = time.time(), 0.0
        for b in tr:
            mix, est, tgt, c = (b[k].to(device) for k in ("mix", "est", "tgt", "c"))
            loss = -si_sdr(net(mix, est, c), tgt).clamp(max=40).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item()
        v = validate(net, va, device)
        hist.append(dict(epoch=ep, train=-tot / STEPS, **v))
        better = v["all"] > best
        best, bad = (v["all"], 0) if better else (best, bad + 1)
        print(f"epoch {ep}  train {-tot / STEPS:+.2f}  val correct {v['right']:+.2f}  wrong {v['wrong']:+.2f}  50/50 {v['all']:+.2f} dB"
              f"  {time.time() - t0:.0f} s" + ("  *" if better else ""), flush=True)
        if better:
            torch.save(dict(model=net.state_dict(), epoch=ep, val=v["all"]), BEST)
        (C.OUT_DIR / "refiner_ft_history.json").write_text(json.dumps(hist, indent=1))
        if bad >= PATIENCE:
            break
    print(f"done: best val 50/50 SI-SDR {best:+.2f} dB -> {BEST}")


@torch.no_grad()
def apply(device):
    """Run the fine-tuned refiner over the saved closed-loop streams (it is applied after the loop, on the stream + pooled memory)."""
    import evaluate as E
    import switch as S
    from data import load_norm
    net = R.load_refiner(device, BEST)
    by_key = {f"{l['subject']}_t{l['trial']}": l for l in S.load_listens()}
    for split in ("val", "test"):
        z = np.load(C.CACHE_DIR / f"loop_{split}.npz")
        rf = []
        for i in range(0, len(z["keys"]), 8):
            s = z["s"][i:i + 8].astype(np.float32)
            mix = np.stack([load_norm(by_key[k]["mix_file"])[:, :s.shape[1]].sum(0) for k in z["keys"][i:i + 8]])
            rf.append(E.refine_stream(net, mix, s, z["pools"][i:i + 8].astype(np.float32), device).astype(np.float16))
        np.savez(C.CACHE_DIR / f"loop_{split}_ft.npz", keys=z["keys"], rf=np.concatenate(rf))
        print("saved", split, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cache:
        build_wrong(a.device)
    elif a.apply:
        apply(a.device)
    else:
        train(a.device)
