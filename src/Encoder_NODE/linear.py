"""Linear baseline for Encoder_NODE: the classic backward model (O'Sullivan et al. 2015).

The attended talker's envelope is reconstructed as a weighted sum of all EEG channels at lags 0..0.5 s
(EEG lags speech), fitted with ridge regression. Each window is decided by which talker's envelope
correlates better with the reconstruction. Same cached EEG (band-passed, Euclidean-aligned), same TrialID
split, same windows (from INIT_S, non-overlapping, purity >= MIN_PURITY) and the same balanced / left / right
accuracies as evaluate.py, so the numbers sit directly next to the deep encoders.

    python linear.py                    # all configs, ridge strength picked on val, test reported
    python linear.py --bands 1-8        # one band only

Configs: EEG band x {subject-specific decoder, one decoder pooled over all subjects}. The best config and
ridge strength are chosen on VALIDATION balanced 1 s accuracy; test is only reported.
Output: results/Encoder_NODE/linear/{summary.json, summary.md}
Note: the filters are zero-phase and the decoder uses EEG up to 0.5 s after each speech sample, as in the
literature; the deep encoders are causal, so this baseline is slightly favoured.
"""
import argparse
import json
import time

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

import config as C
from data import Store

FS = 64
N_LAG = int(0.5 * FS) + 1                       # 0..0.5 s
LAMBDAS = 10.0 ** np.arange(-3, 4)              # relative to mean eigenvalue of X'X
DEC_WIN, DEC_HOP = int(C.DEC_WIN_S * FS), int(C.DEC_HOP_S * FS)
START = int(C.INIT_S * FS)                      # evaluation starts after the encoders' warm-up


def bandpass(x, band):
    sos = butter(4, band, btype="band", fs=C.EEG_FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def zs(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


def prep_eeg(trial, band):
    """(62, 7680) at 128 Hz -> (62, 3840) at 64 Hz, band-passed, z-scored."""
    x = trial.astype(np.float64)
    if band is not None:
        x = bandpass(x, band)
    return zs(resample_poly(x, 1, 2, axis=-1))


def prep_env(feats, band):
    """(2, 16, 7680) env_feats -> (2, 3840): broadband envelope (mean of the 8 band envelopes) per talker."""
    e = feats[:, :C.ENV_BANDS].mean(1).astype(np.float64)
    if band is not None:
        e = bandpass(e, band)
    return zs(resample_poly(e, 1, 2, axis=-1))


def lagged(x):
    """(62, T) -> (T, 62 * N_LAG): row t holds x[:, t .. t + N_LAG - 1] (zeros past the end)."""
    ch, T = x.shape
    xp = np.pad(x, ((0, 0), (0, N_LAG - 1)))
    idx = np.arange(T)[:, None] + np.arange(N_LAG)[None]
    return xp[:, idx].transpose(1, 0, 2).reshape(T, ch * N_LAG).astype(np.float32)


def window_pearson(r, env, n, hop, start):
    """r (T,), env (2, T) -> (2, nW) Pearson inside windows [start + k*hop, + n)."""
    T = len(r)
    starts = np.arange(start, T - n + 1, hop)
    out = np.empty((2, len(starts)))
    for k, s in enumerate(starts):
        a = r[s:s + n] - r[s:s + n].mean()
        b = env[:, s:s + n] - env[:, s:s + n].mean(1, keepdims=True)
        out[:, k] = (b @ a) / (np.sqrt((a * a).sum() * (b * b).sum(1)) + 1e-12)
    return out, starts


def acc(correct, side):
    side, correct = np.asarray(side), np.asarray(correct, float)
    per = {s: float(correct[side == s].mean()) if np.any(side == s) else float("nan") for s in (0, 1)}
    return dict(balanced=float(np.nanmean([per[0], per[1]])), left=per[0], right=per[1], n=int(len(correct)))


def score_listens(recons, envs, labs, wins=C.EVAL_WINS_S):
    """recons/envs/labs per listen -> matching accuracy per window length + 1 s window gate every 0.25 s."""
    out = {}
    for w in wins:
        n = int(round(w * FS))
        corr, side = [], []
        for r, e, lab in zip(recons, envs, labs):
            sc, starts = window_pearson(r, e, n, n, START)
            for k, s in enumerate(starts):
                seg = lab[s:s + n]
                p0, p1 = (seg == 0).mean(), (seg == 1).mean()
                if max(p0, p1) < C.MIN_PURITY:
                    continue
                wl = int(p1 > p0)
                corr.append(sc[wl, k] > sc[1 - wl, k]); side.append(wl)
        out[f"match_{w}s"] = acc(corr, side)
    corr, side = [], []
    for r, e, lab in zip(recons, envs, labs):                 # same decision grid as gate_window
        sc, starts = window_pearson(r, e, DEC_WIN, DEC_HOP, START)
        for k, s in enumerate(starts):
            last = lab[s + DEC_WIN - DEC_HOP:s + DEC_WIN]
            p0, p1 = (last == 0).mean(), (last == 1).mean()
            if p0 + p1 <= 0.5:
                continue
            true = int(p1 > p0)
            corr.append((sc[1, k] > sc[0, k]) == bool(true)); side.append(true)
    out["gate_window"] = acc(corr, side)
    return out


class Data:
    """Per-subject lagged design matrices and targets for one EEG band."""

    def __init__(self, store, band):
        self.store, self.band = store, band
        self.env = {t: prep_env(f, band) for t, f in store.feats.items()}
        self.cache = {}

    def eeg(self, l, mirror=False):
        key = (l["subject"], l["trial"], mirror)
        if key not in self.cache:
            x = self.store.eeg[l["subject"]][l["trial"]]
            if mirror:
                x = x[C.MIRROR_PERM]
            self.cache[key] = prep_eeg(x, self.band)
        return self.cache[key]

    def lab(self, l):
        return l["labels"][::2]

    def gram(self, listens):
        """X'X and X'y over the known-label samples of these listens (target = attended envelope)."""
        D = C.N_CH * N_LAG
        xtx, xty = np.zeros((D, D)), np.zeros(D)
        for l in listens:
            X, lab = lagged(self.eeg(l)), self.lab(l)
            m = lab >= 0
            y = self.env[l["trigger"]][lab[m], np.flatnonzero(m)]
            Xm = X[m].astype(np.float64)
            xtx += Xm.T @ Xm
            xty += Xm.T @ y
        return xtx, xty


def solve(xtx, xty, lam):
    D = len(xty)
    return np.linalg.solve(xtx + lam * np.trace(xtx) / D * np.eye(D), xty).astype(np.float32)


def evaluate(data, decoders, listens, control=None):
    """decoders: subject -> weights. control None | 'mirror' | 'shuffle'."""
    recons, envs, labs = [], [], []
    for l in listens:
        src = data.store.partner(l) if control == "shuffle" else l
        X = lagged(data.eeg(src, mirror=control == "mirror"))
        recons.append(X @ decoders[l["subject"]])
        envs.append(data.env[l["trigger"]]); labs.append(data.lab(l))
    return score_listens(recons, envs, labs)


def run_band(store, band, splits):
    t0 = time.time()
    data = Data(store, band)
    subjects = store.subjects
    grams = {s: data.gram([l for l in splits["train"] if l["subject"] == s]) for s in subjects}
    pooled = (sum(g[0] for g in grams.values()), sum(g[1] for g in grams.values()))
    print(f"  band {band}: grams built in {time.time() - t0:.0f} s", flush=True)
    results = {}
    for mode in ("subject", "pooled"):
        curve, best = [], None
        for lam in LAMBDAS:
            dec = {s: solve(*(grams[s] if mode == "subject" else pooled), lam) for s in subjects}
            v = evaluate(data, dec, splits["val"])
            curve.append(dict(lam=float(lam), val_match_1s=v["match_1.0s"]["balanced"]))
            if best is None or v["match_1.0s"]["balanced"] > best[0]:
                best = (v["match_1.0s"]["balanced"], lam, dec, v)
        _, lam, dec, v = best
        res = dict(lam=float(lam), curve=curve, val=v, test=evaluate(data, dec, splits["test"]),
                   test_mirror=evaluate(data, dec, splits["test"], "mirror"),
                   test_shuffle=evaluate(data, dec, splits["test"], "shuffle"))
        print(f"  band {band} {mode:7s} lam {lam:g}: val 1 s {v['match_1.0s']['balanced']:.3f} | test 1 s "
              f"{res['test']['match_1.0s']['balanced']:.3f} (right {res['test']['match_1.0s']['right']:.3f}) "
              f"4 s {res['test']['match_4.0s']['balanced']:.3f}", flush=True)
        results[mode] = res
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", nargs="+", default=["1-8", "0.5-32", "1-4", "4-8"],
                    help="EEG/envelope band per config; 0.5-32 = the cache as is")
    ap.add_argument("--table_only", action="store_true", help="rebuild summary.md from summary.json")
    args = ap.parse_args()
    d = C.OUT_DIR / "linear"
    if args.table_only:
        s = json.load(open(d / "summary.json"))
        write_table(s["configs"], tuple(s["best"]), d)
        return
    store = Store("env")
    splits = {s: store.split(s) for s in ("train", "val", "test")}
    print(f"{len(splits['train'])} train / {len(splits['val'])} val / {len(splits['test'])} test listens, "
          f"{C.N_CH * N_LAG} weights per decoder")
    out = {}
    for b in args.bands:
        lo, hi = map(float, b.split("-"))
        out[b] = run_band(store, None if (lo, hi) == C.BANDPASS else (lo, hi), splits)

    best = max(((b, m) for b in out for m in out[b]), key=lambda k: out[k[0]][k[1]]["val"]["match_1.0s"]["balanced"])
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "summary.json", "w") as f:
        json.dump(dict(best=list(best), configs=out), f, indent=1)
    write_table(out, best, d)


def write_table(out, best, d):
    lines = ["| Config | λ | Val 1 s | Test 0.5 s | Test 1 s (bal / right) | Test 2 s | Test 4 s | Gate (1 s every 0.25 s) | Mirror 1 s | Shuffle 1 s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for b in out:
        for m, r in out[b].items():
            t = r["test"]
            star = " **(best on val)**" if (b, m) == best else ""
            lines.append(f"| {b} Hz, {m}{star} | {r['lam']:g} | {r['val']['match_1.0s']['balanced']*100:.1f} | "
                         f"{t['match_0.5s']['balanced']*100:.1f} | {t['match_1.0s']['balanced']*100:.1f} / "
                         f"{t['match_1.0s']['right']*100:.1f} | {t['match_2.0s']['balanced']*100:.1f} | "
                         f"{t['match_4.0s']['balanced']*100:.1f} | {t['gate_window']['balanced']*100:.1f} | "
                         f"{r['test_mirror']['match_1.0s']['balanced']*100:.1f} | "
                         f"{r['test_shuffle']['match_1.0s']['balanced']*100:.1f} |")
    for run in ("gru_mel", "cde_env", "cde_mel", "none_mel"):
        p = C.OUT_DIR / f"test_{run}" / "summary.json"
        if p.exists():
            s = json.load(open(p))["normal"]
            lines.append(f"| deep: {run} | – | – | {s['match_0.5s']['balanced']*100:.1f} | "
                         f"{s['match_1.0s']['balanced']*100:.1f} / {s['match_1.0s']['right']*100:.1f} | "
                         f"{s['match_2.0s']['balanced']*100:.1f} | {s['match_4.0s']['balanced']*100:.1f} | "
                         f"{s['gate_window']['balanced']*100:.1f} | | |")
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
