"""Check: how much "which talker" evidence does this EEG carry for envelope matching on NEW recordings?

    python check_decoder.py     # -> results/switch_tse/v2/decoder_check.md / .json (GPU, a few minutes)

Classic backward model (stimulus reconstruction, O'Sullivan et al. 2015): ridge regression from EEG lags 0-250 ms
(62 channels, 1-8 Hz, 64 Hz) to the attended talker's speech envelope (loudness-normalised audio, 1-8 Hz, 64 Hz).
Trained on the training recordings (lead-in before the first marker dropped), ridge strength chosen on validation,
scored on the test recordings: per window, margin = r(reconstruction, left envelope) - r(reconstruction, right),
AUC against the attended side (windows that are one attention state only). Two versions: one decoder for all
subjects, and one per subject. Compared with NODE_V2's margin (AUC 0.553 per 2 s on test).
"""
import json

import numpy as np
import torch
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from sklearn.metrics import roc_auc_score

import config as C
import switch as S
from data import load_norm

FS = 64
LAGS = int(0.25 * FS) + 1                                    # 0..250 ms
WINS = (1.0, 2.0, 5.0, 10.0)
LAMBDAS = 10.0 ** np.arange(-2, 6)
SOS = butter(4, [1, 8], "bandpass", fs=FS, output="sos")


def envelope(x):                                              # 16 kHz -> 64 Hz, 1-8 Hz
    e = np.abs(hilbert(x)) ** 0.6
    e = resample_poly(e, 1, C.SR // FS)
    return sosfiltfilt(SOS, e).astype(np.float32)


def load():
    listens = S.load_listens()
    envs, eegs = {}, {}
    for m in sorted({l["mix_file"] for l in listens}):
        x = load_norm(m)
        envs[m] = np.stack([envelope(x[0]), envelope(x[1])])
    for s in sorted({l["subject"] for l in listens}, key=lambda v: int(v[1:])):
        e = np.load(C.NODE_CACHE / f"eeg_{s}.npy").astype(np.float32)     # (60, 62, 7680) at 128 Hz
        e = resample_poly(e, 1, 2, axis=-1)
        eegs[s] = sosfiltfilt(SOS, e, axis=-1).astype(np.float32)
    for l in listens:
        lab = l["labels"][::2][:C.TRIAL_SAMPLES // 2]                     # 64 Hz, -1 before the first marker
        env = envs[l["mix_file"]]
        n = min(env.shape[1], lab.shape[0])
        l["env"], l["lab64"], l["eeg"] = env[:, :n], lab[:n], eegs[l["subject"]][l["trial"]][:, :n]
    return listens


def lagged(eeg):                                              # (62, T) -> (T, 62 * LAGS): EEG at t .. t + 250 ms
    T = eeg.shape[1]
    pad = np.pad(eeg, ((0, 0), (0, LAGS - 1)))
    return np.concatenate([pad[:, k:k + T] for k in range(LAGS)], 0).T


def fit(listens, device):
    """-> X'X and X'y over the attended samples (labelled), as torch float64."""
    d = 62 * LAGS
    xtx = torch.zeros(d, d, dtype=torch.float64, device=device)
    xty = torch.zeros(d, dtype=torch.float64, device=device)
    for l in listens:
        ok = l["lab64"] >= 0
        if not ok.any():
            continue
        X = torch.from_numpy(lagged(l["eeg"])[ok]).to(device, torch.float64)
        y = torch.from_numpy(l["env"][l["lab64"][ok], np.flatnonzero(ok)]).to(device, torch.float64)
        xtx += X.T @ X
        xty += X.T @ y
    return xtx, xty


def solve(xtx, xty, lam):
    d = xtx.shape[0]
    reg = lam * torch.trace(xtx) / d
    return torch.linalg.solve(xtx + reg * torch.eye(d, dtype=xtx.dtype, device=xtx.device), xty)


def margins(listens, w, device, win_s):
    """Per window of one attention state: (margin r_left - r_right, label 1 = left)."""
    n, out = int(win_s * FS), []
    wv = w.float()
    for l in listens:
        rec = (torch.from_numpy(lagged(l["eeg"])).to(device) @ wv).cpu().numpy()
        lab, env = l["lab64"], l["env"]
        for a in range(0, len(lab) - n + 1, n // 2 if n >= 2 else 1):
            seg = lab[a:a + n]
            if seg[0] < 0 or (seg != seg[0]).any():
                continue
            r = [np.corrcoef(rec[a:a + n], env[k, a:a + n])[0, 1] for k in (0, 1)]
            out.append((r[0] - r[1], int(seg[0] == 0)))
    m, y = np.array(out).T
    return m, y


def auc(listens, w, device, win_s):
    m, y = margins(listens, w, device, win_s)
    return float(roc_auc_score(y, m)), float(np.mean((m > 0) == (y > 0.5))), len(y)


def main():
    device = "cuda"
    listens = load()
    sp = {s: [l for l in listens if l["split"] == s] for s in ("train", "val", "test")}
    res = {}

    # one decoder for all subjects
    xtx, xty = fit(sp["train"], device)
    lam = max(LAMBDAS, key=lambda lm: auc(sp["val"], solve(xtx, xty, lm), device, 2.0)[0])
    w = solve(xtx, xty, lam)
    res["all subjects"] = {"lambda": float(lam), **{f"{t:g}s": dict(zip(("auc", "acc", "n"), auc(sp["test"], w, device, t)))
                                                     for t in WINS},
                           "train_2s": dict(zip(("auc", "acc", "n"), auc(sp["train"][:144], w, device, 2.0)))}
    print("all subjects:", res["all subjects"], flush=True)

    # one decoder per subject (lambda chosen on that subject's validation listens, pooled scoring)
    per = {t: [] for t in WINS}
    for s in sorted({l["subject"] for l in listens}, key=lambda v: int(v[1:])):
        tr, va, te = ([l for l in sp[k] if l["subject"] == s] for k in ("train", "val", "test"))
        xtx, xty = fit(tr, device)
        lam = max(LAMBDAS, key=lambda lm: auc(va, solve(xtx, xty, lm), device, 2.0)[0])
        ws = solve(xtx, xty, lam)
        for t in WINS:
            per[t].append(margins(te, ws, device, t))
    res["per subject"] = {}
    for t in WINS:
        m = np.concatenate([a for a, _ in per[t]]); y = np.concatenate([b for _, b in per[t]])
        res["per subject"][f"{t:g}s"] = dict(auc=float(roc_auc_score(y, m)), acc=float(np.mean((m > 0) == (y > 0.5))),
                                             n=int(len(y)))
    print("per subject:", res["per subject"], flush=True)

    md = ["## How much \"which talker\" evidence the EEG carries (test recordings, new stimuli)", "",
          "Backward model (envelope reconstruction from EEG lags 0-250 ms, ridge), trained on the training recordings. "
          "AUC per window of one attention state (0.5 = chance). NODE_V2's margin, for comparison: AUC 0.553 per 2 s "
          "(test), 0.75 on its training stimuli. The stay/switch block needs about 0.60 to start switching, about 0.70 "
          "to break even and about 0.80 for a clear gain (switch_block_test.md).", "",
          "| Decoder | " + " | ".join(f"{t:g} s" for t in WINS) + " |", "|---|" + "---|" * len(WINS)]
    for name in ("all subjects", "per subject"):
        md.append(f"| linear, {name} | " + " | ".join(f"{res[name][f'{t:g}s']['auc']:.3f} ({100 * res[name][f'{t:g}s']['acc']:.0f} %)"
                                                     for t in WINS) + " |")
    md.append("| NODE_V2 (in the loop) | – | 0.553 (54 %) | – | – |")
    md += ["", f"Cells: AUC (accuracy of the sign). Linear decoder on training recordings (2 s): AUC "
               f"{res['all subjects']['train_2s']['auc']:.3f}."]
    (C.OUT_DIR / "decoder_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (C.OUT_DIR / "decoder_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
