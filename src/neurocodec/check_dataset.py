"""Inspect the dataset before training: StimList mapping, 179/184 timeline and EEG/audio alignment.

    python check_dataset.py              # S1
    python check_dataset.py S5 S12       # other subjects

For each subject:
  * the trigger -> StimList -> mixed_XXX.wav mapping and the attention switches of the first trials
  * an alignment gate: a backward model (EEG -> mixture envelope) must reconstruct the CORRECT
    trial's envelope better than a MISMATCHED one. If it does not, the EEG is not time-locked to
    the audio and no model can learn from it (this is what caught the channel/trial axis swap).
"""
import sys
from collections import Counter

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

import config as C
import dataset_io as D
from aad_baseline import FS, LAGS, envelope, lag_matrix


def show_mapping(subj, data, events, stim):
    rows = [D.stim_row(ev, stim) for ev in events]
    codes = Counter(c for ev in events for c, _ in ev if c in C.LABEL_CODES)
    print(f"{subj}: {data.shape[0]} trials x {data.shape[1]} ch x {data.shape[2]} samples "
          f"@ {C.EEG_FS} Hz | {len({int(r['TrialID']) for r in rows})} distinct stimuli | "
          f"markers {dict(codes)}")
    for k in range(3):
        r, ev = rows[k], events[k]
        spk = D.speaker_timeline(ev, data.shape[2])
        marks = [(c, round(t, 2)) for c, t in ev if c in C.LABEL_CODES]
        print(f"  trial {k}: trigger {int(r['Trigger'])} -> TrialID {int(r['TrialID'])} "
              f"{D.audio_path(r).name} ({r['EarCondition']})\n"
              f"           markers {marks}\n"
              f"           attended: {100 * (spk == 0).mean():.0f}% left / "
              f"{100 * (spk == 1).mean():.0f}% right / {100 * (spk < 0).mean():.0f}% unknown")
    return rows


def alignment_gate(data, rows, alpha=10.0):
    """Cross-validated correct vs mismatched envelope reconstruction. -> (r_correct, r_mismatched)"""
    sos = butter(3, (1.0, 8.0), btype="band", fs=C.EEG_FS, output="sos")
    envs = {}
    pairs = []
    for x, r in zip(data, rows):
        x = sosfiltfilt(sos, x - x.mean(0), axis=1)
        x = resample_poly(x, FS, C.EEG_FS, axis=1)
        X = lag_matrix((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True), LAGS)
        stem = D.audio_path(r).stem
        if stem not in envs:
            e = envelope(D.load_stereo(D.audio_path(r)).mean(0), C.CODEC_SR)
            envs[stem] = (e - e.mean()) / e.std()
        n = min(len(X), len(envs[stem]))
        pairs.append((X[:n], stem))
    ok, bad = [], []
    for f in range(4):
        tr = [p for i, p in enumerate(pairs) if i % 4 != f]
        te = [p for i, p in enumerate(pairs) if i % 4 == f]
        XtX = sum(X.T @ X for X, _ in tr)
        Xty = sum(X.T @ envs[s][:len(X)] for X, s in tr)
        w = np.linalg.solve(XtX + alpha * np.trace(XtX) / len(XtX) * np.eye(len(XtX)), Xty)
        for i, (X, s) in enumerate(te):
            rec = X @ w
            other = te[(i + 1) % len(te)][1]
            ok.append(np.corrcoef(rec, envs[s][:len(rec)])[0, 1])
            bad.append(np.corrcoef(rec, envs[other][:len(rec)])[0, 1])
    return float(np.mean(ok)), float(np.mean(bad)), float(np.mean(np.array(ok) > np.array(bad)))


def main():
    stim = D.load_stimlist()
    for subj in sys.argv[1:] or ["S1"]:
        data, events = D.load_subject(subj)
        rows = show_mapping(subj, data, events, stim)
        r_ok, r_bad, frac = alignment_gate(data, rows)
        verdict = "OK" if r_ok > 0.02 and frac > 0.7 else "FAIL: EEG is not time-locked to the audio"
        print(f"  alignment: correct r={r_ok:+.3f}  mismatched r={r_bad:+.3f}  "
              f"correct wins {100 * frac:.0f}% of trials -> {verdict}\n")


if __name__ == "__main__":
    main()
