"""Run the real closed loop on a split and SAVE the streams and the filter's per-step beliefs, so the output gate can be tuned
offline on real SI-SDR (gate_tune.py). Same loop as sage_loop.py / switch_tse evaluate.py; no scoring here.
    python val_loop.py --split val ; python val_loop.py --split test       -> ../cache/loop_<split>.npz
"""
import argparse
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True
import config as C
import evaluate as E
import sage_loop as SL
import switch as S
from data import load_norm
from model import FrozenDAC, LatentNorm, load_generator
from refiner import load_refiner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=C.LOOP_BATCH)
    a = ap.parse_args()
    dev = "cuda"
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, device=dev)
    dac, norm, rnet = FrozenDAC(dev), LatentNorm().to(dev), load_refiner(dev)
    C.N_STEPS = C.RF_STEPS
    mf = SL.SageMargin(dev, "node_pretrained")
    mf.run = "node_pretrained"
    listens = [l for l in S.load_evidence(S.load_listens(), "node_pretrained", "node") if l["split"] == a.split][:a.max_listens]
    keep = {k: [] for k in ("s", "rf", "po", "mem", "pools")}
    for i in range(0, len(listens), a.batch_size):
        ch = listens[i:i + a.batch_size]
        ext = {}
        s_c, _, mem, hp = E.run_loop(ch, mf.store, gen, dac, norm, mf, dev, out=ext)
        mx = np.stack([load_norm(l["mix_file"])[:, :s_c.shape[1]].sum(0) for l in ch])
        rf = E.refine_stream(rnet, mx, s_c, ext["pools"], dev)
        keep["s"].append(s_c.astype(np.float16)); keep["rf"].append(rf.astype(np.float16))
        keep["po"].append(mf.last.po); keep["mem"].append(np.asarray(mem)); keep["pools"].append(ext["pools"].astype(np.float16))
        print(f"  {min(i + a.batch_size, len(listens))}/{len(listens)}", flush=True)
    C.CACHE_DIR.mkdir(exist_ok=True)
    np.savez(C.CACHE_DIR / f"loop_{a.split}.npz", keys=np.array([f"{l['subject']}_t{l['trial']}" for l in listens]),
             **{k: np.concatenate(v) for k, v in keep.items()})
    print("saved", C.CACHE_DIR / f"loop_{a.split}.npz")


if __name__ == "__main__":
    main()
