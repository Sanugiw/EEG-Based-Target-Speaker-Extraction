"""Score trained runs on fixed windows of a split (train fit vs. validation) and time one window end to end.

    python -m src.eeg_diffusion.solospeech.eval_splits --runs proposed eeg_e eeg_e_ear noeeg --splits train val
    python -m src.eeg_diffusion.solospeech.eval_splits --latency_only

Windows: the same balanced list as validation (half contain an attention switch), 4 s, EMA weights of best_sisdr.pt,
DDIM 20 steps. Metrics at 16 kHz against the dynamically attended talker: SI-SDR, SI-SDRi, selection
(SI-SDR to attended > SI-SDR to unattended). Training windows carry no random gain here.
Writes results/eeg_diffusion/solospeech/eval_splits/{windows.csv, summary.json, latency.json}.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from .dataset import Data, Windows
from .frozen import ROOT, load_cfg
from .w2v import make_codec
from .metrics import si_sdr_torch
from .model import Extractor
from .drift import DriftExtractor
from .sde import SDEExtractor


def load_run(run, device):
    ck = torch.load(ROOT / "checkpoints/eeg_diffusion/solospeech" / run / "best_sisdr.pt", map_location="cpu",
                    weights_only=False)
    Model = dict(drift=DriftExtractor, sde=SDEExtractor).get(ck["cfg"]["model"].get("generator", "ddim"), Extractor)
    m = Model(ck["cfg"], ck["stats"])
    m.load_state_dict(ck["ema"])
    return m.to(device).eval(), ck


@torch.no_grad()
def score(model, dac, ds, steps, device, bs=16):
    rows = []
    gen = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(len(ds), i + bs))]
        b = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
        zm = dac.encode(b["mix"].float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.sample(zm, b["feats"], steps, b.get("cue"), generator=gen)
        y = dac.decode(z.float(), ds.data.win)
        s, s_mix = si_sdr_torch(y, b["target"]), si_sdr_torch(b["mix"], b["target"])
        s_oth = si_sdr_torch(y, b["other"])
        sw = (b["lab50"] != b["lab50"][:, :1]).any(1)
        for k in range(len(items)):
            rows.append(dict(li=int(b["li"][k]), s0=int(b["s0"][k]), switch=bool(sw[k]), si_sdr=float(s[k]),
                             si_sdri=float(s[k] - s_mix[k]), si_sdr_mix=float(s_mix[k]), correct=float(s[k] > s_oth[k])))
    return rows


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def latency(model, dac, ds, steps, device, reps=20):
    """Batch 1, one 4 s window: DAC encode, conditioner + DDIM sampling, DAC decode (ms)."""
    b = {k: v[None].to(device) for k, v in ds[0].items()}
    t = {"dac_encode": [], "cond_and_sampling": [], "dac_decode": []}
    for r in range(reps + 3):
        t0 = sync()
        zm = dac.encode(b["mix"].float())
        t1 = sync()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.sample(zm, b["feats"], steps, b.get("cue"))
        t2 = sync()
        dac.decode(z.float(), ds.data.win)
        t3 = sync()
        if r >= 3:
            for k, v in zip(t, (t1 - t0, t2 - t1, t3 - t2)):
                t[k].append(1000 * v)
    out = {k: float(np.median(v)) for k, v in t.items()}
    out["total_ms"] = sum(out.values())
    out["per_ddim_step_ms"] = out["cond_and_sampling"] / steps
    win_s = ds.data.win / ds.data.sr
    out.update(window_s=win_s, rtf=out["total_ms"] / 1000 / win_s, steps=steps,
               algorithmic_latency_s=win_s, gpu=torch.cuda.get_device_name())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["proposed", "eeg_e", "eeg_e_ear", "noeeg"])
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--latency_only", action="store_true")
    ap.add_argument("--no_latency", action="store_true")
    ap.add_argument("--tag", default=None, help="output suffix (default: from the run list)")
    a = ap.parse_args()
    device = "cuda"
    cfg = load_cfg()
    out = ROOT / cfg["paths"]["results"] / "eval_splits"
    out.mkdir(parents=True, exist_ok=True)
    data = Data(cfg, ROOT / cfg["paths"]["cache"] / "eeg_feats.npy")
    codecs = {}

    def codec(ck):                                               # one codec per speech encoder (dac / w2v)
        kind = ck["cfg"]["model"].get("speech", "dac")
        if kind not in codecs:
            codecs[kind] = make_codec(ck["cfg"], device)
        return codecs[kind]
    sets = {s: Windows(data, cfg, s, train=False, n_fixed=a.n, seed=1) for s in a.splits}

    if not a.no_latency:
        model, ck0 = load_run(a.runs[0], device)
        dac = codec(ck0)
        lat = {"run": a.runs[0]}
        for steps in sorted({a.steps, 1, 5, 10, 50}):
            lat[f"steps_{steps}"] = latency(model, dac, sets[a.splits[-1]], steps, device)
        (out / f"latency_{a.runs[0]}.json" if a.runs[0] != "proposed" else out / "latency.json").write_text(json.dumps(lat, indent=2))
        print(json.dumps(lat[f"steps_{a.steps}"], indent=2), flush=True)
        if a.latency_only:
            return

    rows, summ = [], {}
    for run in a.runs:
        model, ck = load_run(run, device)
        dac = codec(ck)
        for split, ds in sets.items():
            r = score(model, dac, ds, a.steps, device)
            df = pd.DataFrame(r)
            s = dict(epoch=ck["epoch"], n=len(df), si_sdr=df.si_sdr.mean(), si_sdri=df.si_sdri.mean(),
                     si_sdr_mix=df.si_sdr_mix.mean(), correct=df.correct.mean(),
                     correct_switch=df[df.switch].correct.mean(), correct_stable=df[~df.switch].correct.mean(),
                     si_sdr_correct=df[df.correct == 1].si_sdr.mean())
            summ[f"{run}/{split}"] = s
            print(run, split, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
            rows += [dict(run=run, split=split, **x) for x in r]
        del model
        torch.cuda.empty_cache()
    tag = "" if a.runs == ["proposed", "eeg_e", "eeg_e_ear", "noeeg"] else "_" + "_".join(a.runs)
    tag = f"_{a.tag}" if a.tag else tag
    pd.DataFrame(rows).to_csv(out / f"windows{tag}.csv", index=False)
    (out / f"summary{tag}.json").write_text(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
