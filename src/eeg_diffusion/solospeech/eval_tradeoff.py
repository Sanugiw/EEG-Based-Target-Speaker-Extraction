"""Quality vs. compute trade-off of the DDIM step count for one run (default: proposed).

    python -m src.eeg_diffusion.solospeech.eval_tradeoff [--run proposed] [--steps 1 5 10 20 50]

Same 96 validation windows as training's model selection (Windows seed 1), EMA weights of best_sisdr.pt, fixed seed.
Per step count: SI-SDR, SI-SDRi, correct talker, wide-band PESQ, STOI at 16 kHz; latency from eval_splits' latency.json.
Writes results/eeg_diffusion/solospeech/eval_tradeoff/{summary.json, windows.csv, tradeoff.png}.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from .dataset import Data, Windows
from .eval_splits import load_run
from .frozen import ROOT, load_cfg
from .metrics import quality, si_sdr_torch
from .w2v import make_codec


@torch.no_grad()
def run_steps(model, dac, ds, steps, device, bs=16):
    rows = []
    gen = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(len(ds), i + bs))]
        b = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
        zm = dac.encode(b["mix"].float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.sample(zm, b["feats"], steps, None, generator=gen)
        y = dac.decode(z.float(), ds.data.win)
        s, s_mix, s_oth = (si_sdr_torch(y, b["target"]), si_sdr_torch(b["mix"], b["target"]),
                           si_sdr_torch(y, b["other"]))
        yc, tc, mc = y.cpu().numpy(), b["target"].cpu().numpy(), b["mix"].cpu().numpy()
        for k in range(len(items)):
            q, qm = quality(yc[k], tc[k]), quality(mc[k], tc[k])
            rows.append(dict(steps=steps, li=int(b["li"][k]), s0=int(b["s0"][k]), si_sdr=float(s[k]),
                             si_sdri=float(s[k] - s_mix[k]), correct=float(s[k] > s_oth[k]), pesq=q["pesq_wb"],
                             stoi=q["stoi"], pesq_mix=qm["pesq_wb"], stoi_mix=qm["stoi"]))
    return rows


def plot(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = [s["steps"] for s in summ]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, (k, lab) in zip(ax, (("si_sdr", "SI-SDR (dB)"), ("pesq", "PESQ (wb)"), ("stoi", "STOI"),
                                ("total_ms", "compute per 4 s window (ms)"))):
        a.plot(st, [s[k] for s in summ], "o-", color="#2a7ab9")
        if k in ("pesq", "stoi"):
            a.axhline(summ[0][k + "_mix"], ls="--", color="grey", label="mixture")
            a.legend(fontsize=8)
        a.set_xscale("log")
        a.set_xticks(st)
        a.set_xticklabels(st)
        a.set_xlabel("DDIM steps")
        a.set_title(lab)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="proposed")
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 5, 10, 20, 50])
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model, ck = load_run(a.run, a.device)
    cfg = ck["cfg"]
    data = Data(cfg, ROOT / cfg["paths"]["cache"] / "eeg_feats.npy")
    ds = Windows(data, cfg, "val", train=False, n_fixed=a.n, seed=1)
    dac = make_codec(cfg, a.device)
    tag = "" if a.run == "proposed" else f"_{a.run}"
    lat = json.loads((ROOT / f"results/eeg_diffusion/solospeech/eval_splits/latency{tag}.json").read_text())
    rows = []
    for s in a.steps:
        rows += run_steps(model, dac, ds, s, a.device)
        print(f"{s} steps done", flush=True)
    df = pd.DataFrame(rows)
    summ = []
    for s, g in df.groupby("steps"):
        l = lat.get(f"steps_{s}", {})
        summ.append(dict(steps=int(s), si_sdr=g.si_sdr.mean(), si_sdri=g.si_sdri.mean(), correct=g.correct.mean(),
                         pesq=np.nanmean(g.pesq), stoi=g.stoi.mean(), pesq_mix=np.nanmean(g.pesq_mix),
                         stoi_mix=g.stoi_mix.mean(), total_ms=l.get("total_ms"), rtf=l.get("rtf"), n=len(g)))
    out = ROOT / f"results/eeg_diffusion/solospeech/eval_tradeoff{tag}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "windows.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(run=a.run, epoch=ck["epoch"], rows=summ), indent=1))
    plot(summ, out / "tradeoff.png")
    print(pd.DataFrame(summ).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
