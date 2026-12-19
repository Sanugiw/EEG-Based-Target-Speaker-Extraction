"""Per-subject linear backward model (EEG -> attended-talker speech envelope): the 'which talker' evidence.

For each subject a ridge decoder maps 0-0.5 s lagged, 1-8 Hz EEG (62 ch, 32 Hz) to the envelope of the talker the listener
attended (talker identity from the audio, not an ear: the same voice on either side is the same target). Fitted on that
subject's TRAIN listens only (stimulus-disjoint from val/test); ridge strength and correlation window chosen on VALIDATION.
Evidence at a decision step T = Pearson(recon, env of left talker) - Pearson(recon, env of right talker) over the last W s,
reconstructing envelope at t from EEG in [t, t + 0.5 s]  =>  uses only EEG up to T (causal), margin > 0 = left voice.
    python matcher.py        -> cache/linmatch.npz, results/linmatch.json
"""
import json
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

sys.dont_write_bytecode = True
import config as C
import data as D

LAGS = int(C.LM_LAG_S * C.LM_FS) + 1


def eeg_feats(x):
    """(62, 7680) -> (T32, 62*LAGS) lagged features; row t holds EEG at t .. t+LAGS-1 (zero padded at the end)."""
    sos = butter(3, C.LM_BAND, btype="band", fs=C.EEG_FS, output="sos")
    y = sosfilt(sos, x.astype(np.float64), axis=-1)[:, ::C.EEG_FS // C.LM_FS]
    y = (y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-8)
    T = y.shape[1]
    yp = np.pad(y, ((0, 0), (0, LAGS - 1)))
    return np.concatenate([yp[:, l:l + T].T for l in range(LAGS)], 1).astype(np.float32)


_ENV = {}


def envelopes(mix_file):
    """(2, T32) standardised envelope of the left / right talker."""
    if mix_file not in _ENV:
        x = D.load_norm(mix_file)
        e = np.stack([resample_poly(np.abs(c) ** C.LM_ENV_POWER, C.LM_FS, C.SR) for c in x])
        e = e[:, :C.TRIAL_SAMPLES // (C.EEG_FS // C.LM_FS)]
        e = np.pad(e, ((0, 0), (0, max(0, C.TRIAL_SAMPLES // (C.EEG_FS // C.LM_FS) - e.shape[1]))))
        _ENV[mix_file] = (e - e.mean(1, keepdims=True)) / (e.std(1, keepdims=True) + 1e-8)
    return _ENV[mix_file]


def labels32(l):
    lab = l["labels"][::C.EEG_FS // C.LM_FS][:C.TRIAL_SAMPLES // (C.EEG_FS // C.LM_FS)]
    return lab


def fit_ridge(Xs, ys, lam):
    d = Xs[0].shape[1]
    A, b = np.zeros((d, d)), np.zeros(d)
    for X, y in zip(Xs, ys):
        A += X.T @ X; b += X.T @ y
    return A, b


def solve(A, b, lam):
    return np.linalg.solve(A + lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), b)


def wcorr(a, b, W):
    """causal sliding Pearson over W frames; a, b (T,) -> (T,) (NaN-free: first W-1 frames use what exists)."""
    k = np.ones(W)
    cs = lambda v: np.cumsum(np.concatenate([[0], v]))
    n = np.minimum(np.arange(1, len(a) + 1), W)
    def s(v):
        c = cs(v); i = np.arange(1, len(v) + 1)
        return c[i] - c[np.maximum(i - W, 0)]
    sa, sb, saa, sbb, sab = s(a), s(b), s(a * a), s(b * b), s(a * b)
    cov = sab / n - sa * sb / n ** 2
    return cov / np.sqrt(np.maximum((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2), 1e-12))


def margins(rec, env, W, times):
    """recon (T32,), env (2, T32) -> margin at each decision time (left - right correlation over the last W s; the
    reconstruction at frame t needs EEG up to t + 0.5 s, so a decision at T scores frames up to T - 0.5 s)."""
    r0, r1 = wcorr(rec, env[0], int(W * C.LM_FS)), wcorr(rec, env[1], int(W * C.LM_FS))
    k = np.clip(np.round((times - C.LM_LAG_S) * C.LM_FS).astype(int) - 1, 0, len(rec) - 1)
    return (r0 - r1)[k]


def main():
    listens = D.load_evidence(D.load_listens())
    eeg = D.load_eeg(listens)
    out, subj = {}, sorted({l["subject"] for l in listens}, key=lambda s: int(s[1:]))
    rec_by = {lam: {} for lam in C.LM_LAMBDAS}
    for s in subj:
        ids = [i for i, l in enumerate(listens) if l["subject"] == s]
        feats = {i: eeg_feats(eeg[i]) for i in ids}
        Xs, ys = [], []
        for i in ids:
            l = listens[i]
            if l["split"] != "train":
                continue
            lab, env = labels32(l), envelopes(l["mix_file"])
            ok = lab >= 0
            att = np.where(lab == 0, env[0], env[1])
            Xs.append(feats[i][ok]); ys.append(att[ok])
        A, b = fit_ridge(Xs, ys, 0)
        for lam in C.LM_LAMBDAS:
            w = solve(A, b, lam)
            for i in ids:
                rec_by[lam][i] = feats[i] @ w
        print(f"  {s} fitted ({len(Xs)} listens)", flush=True)
    # choose lambda and window on validation by AUC of (margin vs attended-left) on valid steps
    from sklearn.metrics import roc_auc_score
    def auc(lam, W, split):
        y, m = [], []
        for i, l in enumerate(listens):
            if l["split"] == split:
                mm = margins(rec_by[lam][i], envelopes(l["mix_file"]), W, l["times"])
                y.append(l["target"][l["valid"]] > 0.5); m.append(mm[l["valid"]])
        return float(roc_auc_score(np.concatenate(y), np.concatenate(m)))
    grid = {(lam, W): auc(lam, W, "val") for lam in C.LM_LAMBDAS for W in C.LM_WINDOWS_S}
    for k, v in grid.items():
        print(f"  lambda {k[0]:g} window {k[1]:g}s: val AUC {v:.3f}")
    lam, W = max(grid, key=grid.get)
    res = dict(lam=lam, win=W, val_grid={f"{k[0]:g}_{k[1]:g}": v for k, v in grid.items()},
               auc={s: auc(lam, W, s) for s in ("train", "val", "test")},
               auc_by_window_test={f"{w:g}": auc(lam, w, "test") for w in C.LM_WINDOWS_S})
    print("chosen", lam, W, res["auc"])
    for i, l in enumerate(listens):
        out[f"{l['subject']}_t{l['trial']}"] = margins(rec_by[lam][i], envelopes(l["mix_file"]), W, l["times"]).astype(np.float32)
    np.savez_compressed(C.CACHE_DIR / "linmatch.npz", **out)
    (C.OUT_DIR / "linmatch.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
