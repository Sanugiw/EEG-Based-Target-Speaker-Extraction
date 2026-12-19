"""Training in three stages: the switching module, the generator, the learned refiner.

    python train.py                     # all stages, resumable (Ctrl-C and rerun); finished stages are skipped
    python train.py --stage switch      # Stage 1: switching.py until the val switching NLL reaches SW_TARGET_NLL
                                        #   (or stops improving), then export its evidence and refit the filter on
                                        #   validation (switch.py --run SWITCH_RUN)
    python train.py --stage generator   # Stage 2: memgen.py (DAC-latent talker memory) -> memgen_best.pt
    python train.py --stage refiner     # Stage 3: refiner.py (cache of generator outputs, then training)
    python train.py --smoke             # a few steps of each stage (checks the loops)

Stage 2 and 3 need no EEG: the memory is taken from the clean target talker (memgen.py, refiner.py). Each stage is
also a script of its own; this file only runs them in order.
"""
import argparse
import subprocess
import sys

import config as C


def switch_stage(smoke):
    """Stage 1, then its evidence for every listen and the filter refitted on validation (skipped when done)."""
    import switching
    switching.train(smoke)
    if smoke:
        return
    if not (C.CACHE_DIR / f"evidence_{C.SWITCH_RUN}.npz").exists():
        switching.export()
    if not (C.CKPT_DIR / f"filter_{C.SWITCH_RUN}_node.pt").exists():
        subprocess.run([sys.executable, "switch.py", "--run", C.SWITCH_RUN, "--evidence", "node"], check=True)


def generator_stage(smoke):
    import memgen
    memgen.train("cuda", smoke)


def refiner_stage(smoke):
    import refiner
    if smoke or not (C.CACHE_DIR / f"{C.RF_TAG}_val.npz").exists():
        refiner.build_cache("cuda", smoke)
    refiner.train("cuda", smoke)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "switch", "generator", "refiner"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.stage in ("all", "switch"):
        print("=== Stage 1: switching", flush=True)
        switch_stage(args.smoke)
    if args.stage in ("all", "generator"):
        print("=== Stage 2: generator (DAC-latent memory)", flush=True)
        generator_stage(args.smoke)
    if args.stage in ("all", "refiner"):
        print("=== Stage 3: learned refiner", flush=True)
        refiner_stage(args.smoke)


if __name__ == "__main__":
    main()
