"""How much of the OTHER talker is left in each output? (test stimuli, correct memory, 4 s windows every 2 s, 16 kHz)

Each output y is decomposed by least squares y ~ a*target + b*other + residual. Reported per window, then median / mean:
  interferer  20 log10 |b|   dB re the interferer in the mixture (0 = untouched, -20 = 10x quieter)
  target      20 log10 |a|   dB re the target in the mixture
  SIR         level of target vs interferer inside the output (dB)
  residual    energy not explained by either talker (codec / generation artefacts), % of the output energy
Also writes the refiner and post-filter versions of the same 4 listening windows as export_audio.py -> Docs/audio/generator_only/.

    python diag_leak.py [--steps 8] [--max_stimuli N]       # -> results/switch_tse/v2/leakage.md / .json
"""
import argparse
import json

import numpy as np
import torch
from scipy.io import wavfile

import config as C
import refiner as R
from model import FrozenDAC, LatentNorm, load_generator

OUT = C.ROOT / "Docs" / "audio" / "generator_only"


def decompose(y, t, o):
    A = np.stack([t, o], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)
    res = y - A @ coef
    a, b = coef
    return dict(interferer=20 * np.log10(abs(b) + 1e-9), target=20 * np.log10(abs(a) + 1e-9),
                sir=20 * np.log10(abs(a) * np.linalg.norm(t) / (abs(b) * np.linalg.norm(o) + 1e-9) + 1e-9),
                residual=100 * float(res @ res) / float(y.astype(np.float64) @ y.astype(np.float64) + 1e-12))


def spectral(y, t, o):
    """Phase-free: |Y|^2 ~ a |T|^2 + b |O|^2 on the STFT power bins (non-negative LS). -> interferer share of the explained power
    (%) and the interferer / target level re the mixture (dB)."""
    from scipy.optimize import nnls
    from scipy.signal import stft
    P = [np.abs(stft(v.astype(np.float64), nperseg=512, noverlap=384)[2]) ** 2 for v in (y, t, o)]
    (a, b), _ = nnls(np.stack([P[1].ravel(), P[2].ravel()], 1), P[0].ravel())
    return dict(sp_share=100 * b * P[2].sum() / (a * P[1].sum() + b * P[2].sum() + 1e-12),
                sp_interferer=10 * np.log10(b + 1e-9), sp_target=10 * np.log10(a + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=C.RF_STEPS)
    ap.add_argument("--max_stimuli", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.RF_STEPS = a.steps
    dev = a.device
    gen = load_generator(C.CKPT_DIR / C.RF_GEN, dev)
    dac, norm, net = FrozenDAC(dev), LatentNorm().to(dev), R.load_refiner(dev)
    audio = R.Audio(("test",))
    audio.items = [i for i in audio.items if i[0] in audio.split("test")[:a.max_stimuli]]
    items = R.windows(audio, "test", 1, None)
    est, pool = R.generate(items, audio, gen, dac, norm, dev, batch=16)
    keep = set(np.linspace(0, len(items) - 1, 4).round().astype(int).tolist()) if a.max_stimuli is None else set()
    rows = {k: [] for k in ("mixture", "generator", "post-filter", "refiner")}
    with torch.no_grad():
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            x = np.stack([audio.wav[m][:, s:s + R.N] for m, s, _, _ in chunk]).astype(np.float32)
            tg = np.array([t for _, _, t, _ in chunk])
            mix = torch.from_numpy(x[:, 0] + x[:, 1]).to(dev)
            e = torch.from_numpy(est[i:i + len(chunk)].astype(np.float32)).to(dev)
            c = torch.from_numpy(pool[i:i + len(chunk)].astype(np.float32)).to(dev)
            outs = {"mixture": mix, "generator": e, "post-filter": R.Refiner.fixed(mix, e), "refiner": net(mix, e, c)}
            outs = {k: v.float().cpu().numpy() for k, v in outs.items()}
            for j in range(len(chunk)):
                t, o = x[j, tg[j]], x[j, 1 - tg[j]]
                for k, v in outs.items():
                    rows[k].append({**decompose(v[j], t, o), **spectral(v[j], t, o)})
                if i + j in keep:
                    n = sorted(keep).index(i + j) + 1
                    scale = 0.9 / max(np.abs(outs[k][j]).max() for k in ("mixture", "generator", "refiner")) 
                    for k in ("post-filter", "refiner"):
                        wavfile.write(OUT / f"ex{n}_{k.replace('-', '')}.wav", C.SR, (np.clip(outs[k][j] * scale, -1, 1) * 32767).astype(np.int16))
    res = {k: {m: dict(median=float(np.median([r[m] for r in v])), mean=float(np.mean([r[m] for r in v])),
                       p10=float(np.percentile([r[m] for r in v], 10)), p90=float(np.percentile([r[m] for r in v], 90)))
               for m in ("interferer", "target", "sir", "residual", "sp_share", "sp_interferer", "sp_target")} for k, v in rows.items()}
    md = [f"## Interferer left in the output (correct memory, {len(items)} test windows, {a.steps} steps)", "",
          "Time domain: least squares y ~ a*target + b*other + residual. Spectral: the same on STFT power (phase-free). Interferer / target: dB re the same talker in the mixture "
          "(0 = unchanged). SIR: target vs interferer inside the output. Residual: % of output energy in neither talker.", "",
          "| Output | Interferer (dB), median [p10, p90] | Target (dB), median | SIR (dB), median | Residual (%), median | "
          "Spectral: interferer share of explained power (%) | Spectral: interferer / target re mixture (dB) |",
          "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        md.append(f"| {k} | {r['interferer']['median']:+.1f} [{r['interferer']['p10']:+.1f}, {r['interferer']['p90']:+.1f}] | "
                  f"{r['target']['median']:+.1f} | {r['sir']['median']:+.1f} | {r['residual']['median']:.1f} | "
                  f"{r['sp_share']['median']:.1f} | {r['sp_interferer']['median']:+.1f} / {r['sp_target']['median']:+.1f} |")
    (C.OUT_DIR / "leakage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (C.OUT_DIR / "leakage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
