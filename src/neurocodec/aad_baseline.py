"""Classical AAD baseline - does this EEG track the attended envelope at all?

    python aad_baseline.py                    # all subjects, ~3 min, CPU only
    python aad_baseline.py --subjects S1 S2 --windows 4 10 30

This is the standard stimulus-reconstruction ("backward model") test from the AAD literature
(O'Sullivan et al. 2015), and it is deliberately NOT a deep model:

    1. EEG -> band-pass 1-8 Hz (delta/theta, where cortical speech tracking lives) -> 64 Hz
    2. speech envelope of each ear = |hilbert| -> low-pass -> 64 Hz -> compressed
    3. ridge regression reconstructs the ATTENDED envelope from the EEG 0-250 ms after it,
       fitted per subject on the training trials, excluding +/-1 s around each switch
    4. on held-out trials, a window is scored correct when
            corr(reconstruction, attended envelope) > corr(reconstruction, unattended)

Why it matters: it is independent of the NeuroCodec model, so it separates "our architecture is
not learning" from "this EEG does not carry decodable attention at this window length". It also
checks the 179/184 direction - systematically BELOW 50% means the labels are inverted, because
this decoder cannot be wrong in a direction-consistent way by chance.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly

import config as C
import data as ND
from dataset_io import nearest_resample

FS = 64                     # analysis rate for both EEG and envelope
BAND = (1.0, 8.0)
LAG_MS = (0, 250)
LAGS = list(range(int(LAG_MS[0] / 1000 * FS), int(LAG_MS[1] / 1000 * FS) + 1))


def envelope(x, sr):
    """Speech envelope: |hilbert| at the FULL rate -> low-pass -> FS Hz -> power-law compression.

    The Hilbert transform must be taken on the broadband signal. Decimating to 1 kHz first gives
    the envelope of a 0-500 Hz lowpassed signal, which discards most of the energy that actually
    modulates the speech envelope.
    """
    from math import gcd
    sr = int(sr)
    e = np.abs(hilbert(np.asarray(x, np.float64)))
    sos = butter(3, 20.0, btype="low", fs=sr, output="sos")
    e = sosfiltfilt(sos, e)
    g = gcd(sr, FS)
    e = resample_poly(e, FS // g, sr // g)
    return np.sign(e) * np.abs(e) ** 0.3


def prep_eeg(eeg):
    sos = butter(3, BAND, btype="band", fs=C.EEG_FS, output="sos")
    x = sosfiltfilt(sos, eeg, axis=1)
    x = resample_poly(x, FS, C.EEG_FS, axis=1)
    return ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)).astype(np.float64)


def lag_matrix(eeg, lags):
    """(ch, T) -> (T, ch*len(lags)) design matrix; row t holds the EEG at t + lag.

    The cortical response FOLLOWS the sound, so the envelope at t is reconstructed from the EEG
    that comes after it. Using EEG from before t instead (the easy mistake) only works at all
    when an extra offset happens to compensate for it.
    """
    T = eeg.shape[1]
    out = np.zeros((T, eeg.shape[0] * len(lags)))
    for i, L in enumerate(lags):
        out[:T - L, i * eeg.shape[0]:(i + 1) * eeg.shape[0]] = eeg[:, L:].T
    return out


# Envelopes depend only on the stimulus, so all 18 subjects share them; this is the expensive
# part (Hilbert transform per trial). The EEG design matrix is NOT cached - at 3840 x 1020 float64
# it is 31 MB per trial, so keeping 60 of them would cost ~2 GB per subject.
_ENV = {}


def envelopes_for(rec):
    stem = rec["audio"]
    if stem not in _ENV:
        aud = np.load(C.AUDIO_CACHE / f"{stem}.npy")
        _ENV[stem] = (envelope(aud[1], rec["sr"]), envelope(aud[2], rec["sr"]))
    return _ENV[stem]


def trial_arrays(rec, lags):
    """-> X (T,F), env0, env1, spk (all at FS), or None if unusable."""
    eeg = np.load(C.EEG_CACHE / rec["eeg"])
    spk = np.load(C.EEG_CACHE / rec["spk"])
    if (spk >= 0).mean() < 0.5:
        return None
    X = lag_matrix(prep_eeg(eeg), lags)
    e0, e1 = envelopes_for(rec)
    s = nearest_resample(spk, min(len(X), len(e0), len(e1)))
    n = len(s)
    return X[:n], e0[:n], e1[:n], s


def stable_mask(spk, guard_s=1.0):
    """True away from attention switches (the transition itself is not modelled)."""
    g = int(guard_s * FS)
    m = spk >= 0
    for k in np.flatnonzero(spk[1:] != spk[:-1]):
        m[max(0, k - g):k + g] = False
    return m


def fit_subject(recs, lags, alpha_grid):
    """Accumulate X'X and X'y over the training trials, then solve for several ridge alphas."""
    F = None
    XtX = Xty = None
    for r in recs:
        a = trial_arrays(r, lags)
        if a is None:
            continue
        X, e0, e1, s = a
        att = np.where(s == 1, e1, e0)
        m = stable_mask(s)
        if m.sum() < FS * 5:
            continue
        Xm, ym = X[m], att[m]
        ym = (ym - ym.mean()) / (ym.std() + 1e-8)
        if XtX is None:
            F = Xm.shape[1]
            XtX, Xty = np.zeros((F, F)), np.zeros(F)
        XtX += Xm.T @ Xm
        Xty += Xm.T @ ym
    if XtX is None:
        return None
    I = np.eye(F) * np.trace(XtX) / F
    return {a: np.linalg.solve(XtX + a * I, Xty) for a in alpha_grid}


def score(recs, w, lags, win_s):
    """Fraction of windows where the reconstruction matches the ATTENDED envelope better."""
    n_ok = n_tot = 0
    for r in recs:
        a = trial_arrays(r, lags)
        if a is None:
            continue
        X, e0, e1, s = a
        rec_env = X @ w
        L = int(win_s * FS)
        for st in range(0, len(s) - L + 1, L):
            seg = slice(st, st + L)
            ss = s[seg]
            if (ss < 0).any() or ss.std() > 0:        # skip unknown and switch-containing windows
                continue
            att, una = (e1[seg], e0[seg]) if ss[0] == 1 else (e0[seg], e1[seg])
            rr = rec_env[seg]
            if rr.std() < 1e-9 or att.std() < 1e-9 or una.std() < 1e-9:
                continue
            ca = np.corrcoef(rr, att)[0, 1]
            cu = np.corrcoef(rr, una)[0, 1]
            n_ok += ca > cu
            n_tot += 1
    return n_ok, n_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    # attention switches every ~13 s, so stable windows longer than ~10 s barely exist
    ap.add_argument("--windows", nargs="*", type=float, default=[2.0, 4.0, 8.0])
    ap.add_argument("--alphas", nargs="*", type=float, default=[1e2, 1e3, 1e4, 1e5])
    args = ap.parse_args()

    lags = LAGS
    index = ND.load_index()
    subjects = args.subjects or sorted({r["subject"] for r in index}, key=C.SUBJECTS.index)
    print(f"backward model: {len(lags)} lags x {C.N_EEG_CHANNELS} ch = "
          f"{len(lags) * C.N_EEG_CHANNELS} features, {FS} Hz, band {BAND} Hz")
    print(f"per subject: fit on train trials, test on val+test trials\n")

    per_subj, totals = {}, defaultdict(lambda: [0, 0])
    for s in subjects:
        recs = [r for r in index if r["subject"] == s]
        tr = [r for r in recs if r["trial_id"] not in set(C.VAL_TRIALS) | set(C.TEST_TRIALS)]
        te = [r for r in recs if r["trial_id"] in set(C.VAL_TRIALS) | set(C.TEST_TRIALS)]
        ws = fit_subject(tr, lags, args.alphas)
        if ws is None:
            print(f"  {s}: no usable trials")
            continue
        # pick alpha on the training trials, then report on held-out trials
        best_a = max(args.alphas, key=lambda a: score(tr[:10], ws[a], lags, 8.0)[0])
        w = ws[best_a]
        row = {}
        for win in args.windows:
            ok, tot = score(te, w, lags, win)
            row[win] = (ok / tot if tot else float("nan"), tot)
            totals[win][0] += ok
            totals[win][1] += tot
        per_subj[s] = {"alpha": best_a, **{str(k): v[0] for k, v in row.items()}}
        print(f"  {s:4s} alpha={best_a:<8.0f} " +
              "  ".join(f"{w:g}s: {row[w][0]*100:5.1f}% (n={row[w][1]})" for w in args.windows),
              flush=True)

    print("\n=== pooled over subjects (chance = 50%) ===")
    for win in args.windows:
        ok, tot = totals[win]
        if not tot:
            continue
        p = ok / tot
        se = (p * (1 - p) / tot) ** 0.5
        z = (p - 0.5) / se if se > 0 else 0
        print(f"  {win:g}s windows: {100*p:.1f}%  (n={tot}, z={z:+.1f})"
              + ("   <-- significantly ABOVE chance" if z > 2.5 else
                 "   <-- significantly BELOW chance: labels inverted" if z < -2.5 else
                 "   <-- not distinguishable from chance"))
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = C.OUT_DIR / "aad_baseline.json"
    out.write_text(json.dumps({"per_subject": per_subj,
                               "pooled": {str(w): {"acc": totals[w][0] / totals[w][1] if totals[w][1] else None,
                                                   "n": totals[w][1]} for w in args.windows}}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
