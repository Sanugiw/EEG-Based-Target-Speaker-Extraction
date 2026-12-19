"""Go / no-go: is linguistic tracking more attention-selective than acoustic tracking on AASD?

Per subject, 2-fold by mixture parity (forward models, EEG 0.5-8 Hz at 64 Hz, speech lags 0-0.8 s, ridge strength
chosen by an inner mixture split of the training half). Feature sets per talker:
  env   broadband envelope + onset envelope                  (track_audio features 0, 9)
  ling  char onset, char surprisal, word onset, word surprisal, word dissimilarity (linguistic_features)
  both  env + ling
A. two-talker forward model [attended, unattended] -> held-out prediction r of each talker's part
   (mean over 62 electrodes); selectivity = (r_att - r_unatt) / (r_att + r_unatt).
B. decoding: attended-only forward model; in held-out windows (4 / 8 / 16 s, purity >= 0.8) the talker whose
   predicted EEG correlates better (mean over electrodes) is chosen.
mix_033 is excluded: Whisper looped ("的国家的国家...") on its right talker.

Run from the project root:  PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.ling_test
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.direction_aad.benchmark import write_json
from src.direction_aad.dasf_checks import clean, paired
from src.direction_aad.track_head import load_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/direction_aad/ling_test/summary.json"
EXCLUDE = {"mix_033.wav"}
LAGS = 52                                                    # 0 .. 0.8 s at 64 Hz
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
WINDOWS = (4, 8, 16)
FEATURE_SETS = ("env", "ling", "both")


def lagged(f):                                               # (F, T) -> (T, F * LAGS), x[t] = f[:, t - lag]
    F_, T = f.shape
    out = np.zeros((T, F_, LAGS))
    for l in range(LAGS):
        out[l:, :, l] = f[:, :T - l].T
    return out.reshape(T, -1)


def ridge(xtx, xty, lam):
    return np.linalg.solve(xtx + lam * np.trace(xtx) / len(xtx) * np.eye(len(xtx)), xty)


def corr_cols(a, b):                                         # mean over columns of Pearson r
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    return float((a * b).mean(0).mean())


def prepare(rows, data, signals, audio, ling, mix_names):
    sos = butter(2, [0.5, 8], btype="band", fs=128, output="sos")
    recs = []
    for r in rows:
        eeg = sosfiltfilt(sos, signals[r].numpy().astype(np.float64), axis=0)
        eeg = eeg.reshape(-1, 2, eeg.shape[1]).mean(1)
        eeg = (eeg - eeg.mean(0)) / (eeg.std(0) + 1e-8)
        m = int(data["mix_idx"][r])
        env = audio[mix_names[m]][:, [0, 9]].astype(np.float64)            # (2, 2, T)
        lin = ling[mix_names[m]].astype(np.float64)                          # (2, 5, T)
        streams = {"env": env, "ling": lin, "both": np.concatenate([env, lin], 1)}
        lab = data["labels"][r].numpy()
        recs.append(dict(eeg=eeg, lab=lab, mix=m, streams={k: [lagged(v[0]), lagged(v[1])] for k, v in streams.items()}))
    return recs


def att_unatt(rec, fs):
    lab = rec["lab"]
    known = lab >= 0
    a = np.where((lab == 1)[:, None], rec["streams"][fs][1], rec["streams"][fs][0])
    u = np.where((lab == 1)[:, None], rec["streams"][fs][0], rec["streams"][fs][1])
    return a[known], u[known], rec["eeg"][known]


def moments(recs, fs, mode):
    xtx = xty = 0
    for rec in recs:
        a, u, y = att_unatt(rec, fs)
        x = np.concatenate([a, u], 1) if mode == "two" else a
        xtx, xty = xtx + x.T @ x, xty + x.T @ y
    return xtx, xty


def fit(recs, fs, mode, lam):
    return ridge(*moments(recs, fs, mode), lam)


def choose_lambda(train, fs):
    halves = ([r for r in train if (r["mix"] // 2) % 2 == 0], [r for r in train if (r["mix"] // 2) % 2 == 1])
    scores = np.zeros(len(LAMBDAS))
    for i, (tr, te) in enumerate((halves, halves[::-1])):
        xtx, xty = moments(tr, fs, "att")
        held = [att_unatt(r, fs) for r in te]
        x, y = np.concatenate([h[0] for h in held]), np.concatenate([h[2] for h in held])
        for j, lam in enumerate(LAMBDAS):
            scores[j] += corr_cols(x @ ridge(xtx, xty, lam), y)
    return LAMBDAS[int(np.argmax(scores))]


def evaluate(train, test, fs):
    lam = choose_lambda(train, fs)
    w2 = fit(train, fs, "two", lam)
    n = w2.shape[0] // 2
    pa, pu, ys = [], [], []
    for rec in test:
        a, u, y = att_unatt(rec, fs)
        pa.append(a @ w2[:n])
        pu.append(u @ w2[n:])
        ys.append(y)
    y = np.concatenate(ys)
    r_att, r_unatt = corr_cols(np.concatenate(pa), y), corr_cols(np.concatenate(pu), y)
    w1 = fit(train, fs, "att", lam)
    counts = {win: [0, 0] for win in WINDOWS}
    for rec in test:
        preds = [rec["streams"][fs][j] @ w1 for j in (0, 1)]
        lab = rec["lab"]
        for win in WINDOWS:
            size = win * 64
            for s in range(0, len(lab) - size + 1, size):
                seg = lab[s:s + size]
                p0, p1 = (seg == 0).mean(), (seg == 1).mean()
                if max(p0, p1) < 0.8:
                    continue
                side = int(p1 > p0)
                rs = [corr_cols(preds[j][s:s + size], rec["eeg"][s:s + size]) for j in (0, 1)]
                counts[win][0] += 1
                counts[win][1] += int(rs[side] > rs[1 - side])
    return dict(lam=lam, r_att=r_att, r_unatt=r_unatt, decode={w: c[1] / max(c[0], 1) for w, c in counts.items()},
                n_windows={w: c[0] for w, c in counts.items()})


def main():
    recordings, subjects, mixtures, data = load_data(SimpleNamespace(device="cpu", gpu_signals=False))
    audio = np.load(ROOT / "cache/direction_aad/track_audio.npz")
    ling = np.load(ROOT / "cache/direction_aad/linguistic.npz")
    mix_names = sorted(k for k in audio.keys())
    per = {fs: [] for fs in FEATURE_SETS}
    for subject in sorted(set(subjects)):
        rows = [i for i, rec in enumerate(recordings) if rec["subject"] == subject and rec["mix_file"] not in EXCLUDE]
        recs = prepare(rows, data, data["signals"], audio, ling, mix_names)
        for fs in FEATURE_SETS:
            halves = [evaluate([r for r in recs if r["mix"] % 2 != h], [r for r in recs if r["mix"] % 2 == h], fs)
                      for h in (0, 1)]
            res = dict(r_att=np.mean([h["r_att"] for h in halves]), r_unatt=np.mean([h["r_unatt"] for h in halves]),
                       decode={w: float(np.mean([h["decode"][w] for h in halves])) for w in WINDOWS},
                       n_windows={w: sum(h["n_windows"][w] for h in halves) for w in WINDOWS},
                       lam=[h["lam"] for h in halves])
            res["selectivity"] = (res["r_att"] - res["r_unatt"]) / (abs(res["r_att"]) + abs(res["r_unatt"]) + 1e-12)
            per[fs].append(res)
        print(f"{subject}: " + " | ".join(
            f"{fs} r_att {per[fs][-1]['r_att']:.4f} r_un {per[fs][-1]['r_unatt']:.4f} dec8 {per[fs][-1]['decode'][8]:.3f}"
            for fs in FEATURE_SETS), flush=True)

    summary = {}
    for fs in FEATURE_SETS:
        r = per[fs]
        summary[fs] = dict(
            r_attended=float(np.mean([x["r_att"] for x in r])), r_unattended=float(np.mean([x["r_unatt"] for x in r])),
            attended_minus_unattended=paired(np.array([x["r_att"] - x["r_unatt"] for x in r])),
            attended_above_zero=paired(np.array([x["r_att"] for x in r])),
            selectivity=paired(np.array([x["selectivity"] for x in r])),
            decoding={w: dict(mean=float(np.mean([x["decode"][w] for x in r])),
                              vs_chance=paired(np.array([x["decode"][w] - 0.5 for x in r])),
                              n_windows=int(sum(x["n_windows"][w] for x in r))) for w in WINDOWS})
    for fs in ("ling", "both"):
        summary[f"{fs}_minus_env"] = dict(
            selectivity=paired(np.array([a["selectivity"] - b["selectivity"] for a, b in zip(per[fs], per["env"])])),
            decoding={w: paired(np.array([a["decode"][w] - b["decode"][w] for a, b in zip(per[fs], per["env"])]))
                      for w in WINDOWS})
    summary["per_subject"] = per
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT, clean(summary))
    for fs in FEATURE_SETS:
        s = summary[fs]
        print(f"{fs:5s} r_att {s['r_attended']:.4f} r_unatt {s['r_unattended']:.4f} selectivity "
              f"{s['selectivity']['mean']:+.3f} | decode " + " ".join(f"{w}s {s['decoding'][w]['mean']:.3f}" for w in WINDOWS))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
