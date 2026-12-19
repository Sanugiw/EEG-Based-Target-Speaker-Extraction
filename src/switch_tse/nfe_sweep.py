"""NFE sweep of the generator with a correct memory (as refiner.py --eval, test stimuli, 4 s windows every 2 s), plus the
generator's speed. Nothing is trained; the generator and the refiner are the v2 checkpoints, unchanged.

    python nfe_sweep.py [--steps 1 2 4 8 16] [--max_stimuli N]    # -> results/switch_tse/v2/nfe_sweep.md / .json

Every Euler step costs two generator passes (conditional + null, classifier-free guidance), so NFE = 2 x steps.
The refiner was trained on 8-step generator outputs: its rows at other step counts are a distribution shift, read
them with that in mind. Speed: one 4 s window, batch 1, bf16, generator only (no DAC), after a warm-up; other jobs on
the shared GPU change these times.
"""
import argparse
import json
import time

import numpy as np
import torch

import config as C
import refiner as R
from model import load_generator, sample


def speed(gen, steps, device, n=10):
    z = torch.randn(1, 200, 1024, device=device)
    c = torch.randn(1, 150, 1024, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(2):
            sample(gen, z, c, 1.0, steps=steps)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            sample(gen, z, c, 1.0, steps=steps)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--max_stimuli", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, a.device)
    out = {}
    for s in a.steps:
        C.RF_STEPS, C.RF_TAG = s, f"nfe{s}"                    # refiner.py reads both at call time; BEST/LAST were bound at import
        print(f"=== {s} steps", flush=True)
        R.evaluate(a.device, a.max_stimuli)
        res = json.load(open(C.OUT_DIR / f"test_clean_nfe{s}.json"))
        sec = speed(gen, s, a.device)
        out[s] = dict(nfe=2 * s, gen=res["gen"], refiner=res["refiner"], pf1=res["pf1"], n=res["n"],
                      gen_seconds=sec, rtf=sec / 4.0)
        for ext in ("json", "md"):
            (C.OUT_DIR / f"test_clean_nfe{s}.{ext}").unlink()  # the per-setting files are folded into nfe_sweep.*
    rows = ["## NFE sweep (correct memory; test stimuli, 4 s windows every 2 s; %d windows)" % next(iter(out.values()))["n"],
            "", "NFE = 2 x steps (conditional + null pass). Generator time: one 4 s window, batch 1, bf16, DAC excluded. "
            "The refiner was trained on 8-step outputs.", "",
            "| Steps | NFE | Generator SI-SDRi (dB) | STOI | PESQ | Refiner SI-SDRi (dB) | STOI | Gen. time (ms) | RTF |",
            "|---|---|---|---|---|---|---|---|---|"]
    for s, r in out.items():
        rows.append(f"| {s} | {r['nfe']} | {r['gen']['si_sdri']:+.2f} | {r['gen']['stoi']:.3f} | {r['gen']['pesq']:.2f} | "
                    f"{r['refiner']['si_sdri']:+.2f} | {r['refiner']['stoi']:.3f} | {1000 * r['gen_seconds']:.0f} | "
                    f"{r['rtf']:.3f} |")
    (C.OUT_DIR / "nfe_sweep.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (C.OUT_DIR / "nfe_sweep.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
