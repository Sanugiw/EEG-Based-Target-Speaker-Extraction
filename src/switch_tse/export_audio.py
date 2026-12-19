"""Listening examples of the generator alone (correct memory, no refiner, no post-filter, no EEG): 4 s test windows,
evenly spaced over the list of test windows (not hand-picked) -> Docs/audio/generator_only/ex<n>_{mixture,target,generator}.wav
(16 kHz, one common gain per example) and examples.json with each window's SI-SDR (mixture, generator).

    python export_audio.py [--n 4] [--steps 8]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

import config as C
import refiner as R
from model import FrozenDAC, LatentNorm, load_generator, si_sdr

OUT = C.ROOT / "Docs" / "audio" / "generator_only"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=C.RF_STEPS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.RF_STEPS = a.steps
    dev = a.device
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, dev)
    dac, norm = FrozenDAC(dev), LatentNorm().to(dev)
    audio = R.Audio(("test",))
    items = R.windows(audio, "test", 1, None)
    pick = [items[i] for i in np.linspace(0, len(items) - 1, a.n).round().astype(int)]
    est, _ = R.generate(pick, audio, gen, dac, norm, dev, batch=a.n)
    OUT.mkdir(parents=True, exist_ok=True)
    info = []
    for j, (m, s0, tgt, k) in enumerate(pick, 1):
        x = audio.wav[m][:, s0:s0 + R.N].astype(np.float32)
        mix, target, other, gen_out = x[0] + x[1], x[tgt], x[1 - tgt], est[j - 1].astype(np.float32)
        t = lambda v: torch.from_numpy(v)[None]
        r = dict(example=j, stimulus=m, start_s=s0 / C.SR, target="left ear" if tgt == 0 else "right ear",
                 steps=a.steps, mixture_sisdr=float(si_sdr(t(mix), t(target))), generator_sisdr=float(si_sdr(t(gen_out), t(target))))
        gain = 0.9 / max(np.abs(v).max() for v in (mix, target, gen_out))
        for name, v in (("mixture", mix), ("target", target), ("generator", gen_out)):
            wavfile.write(OUT / f"ex{j}_{name}.wav", C.SR, (np.clip(v * gain, -1, 1) * 32767).astype(np.int16))
        info.append(r)
        print(r)
    (OUT / "examples.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
