"""Three cheap checks before building the Dwell-Aware Switching Forward model (DASF).

1. build_up   Does speech tracking of the newly attended talker grow with time since a switch?
              Saved InfoNCE tracking head (and per-subject ridge), test mixtures of the five unseen-mixture folds;
              2 s windows starting tau = -4 .. +12 s from each marked switch, scored against the new talker.
2. per_ear    Does each ear's talker drive the opposite hemisphere more (dichotic contralateral dominance)?
              Forward TRF (broadband envelope, lags 0-0.5 s) per subject, 2-fold cross-validated by mixture;
              hemisphere index D = mean prediction r over right-hemisphere minus left-hemisphere electrodes.
              Also: is the unattended talker tracked at all (attended vs unattended forward model)?
3. switch_erp Is there a switch-locked EEG response beyond the keypress? Switch presses vs repeat presses
              (same side pressed again: a press without a switch), per electrode group and time window.

Run from the project root:  PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.dasf_checks
Output: results/direction_aad/dasf_checks/summary.json
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

from src.NODE_V2 import config as NC
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import load_eeg_mat
from src.direction_aad.track_head import (FS, TrackHead, load_data, reconstruct, ridge_baseline, span_scores,
                                          speech_embeddings)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/direction_aad/dasf_checks"
TAUS = np.arange(-4, 13)                                   # window start relative to the marked switch (s)
GROUPS = {
    "motor": ["FC3", "FC1", "FCZ", "FC2", "FC4", "C3", "C1", "CZ", "C2", "C4", "CP3", "CP1", "CPZ", "CP2", "CP4"],
    "parietal": ["P3", "P1", "PZ", "P2", "P4", "PO3", "POZ", "PO4"],
    "temporal": ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "C5", "C6", "CP5", "CP6"],
    "frontal": ["F3", "F1", "FZ", "F2", "F4"],
}
TEMPORAL_PAIRS = ["FT7", "T7", "TP7", "C5", "CP5", "FC5"]
ERP_WINDOWS = {"pre_press_-0.5_0": (-0.5, 0.0), "early_0_0.25": (0.0, 0.25), "p300_0.25_0.6": (0.25, 0.6),
               "late_0.6_1.2": (0.6, 1.2)}
RNG = np.random.default_rng(0)


def clean(obj):
    """JSON-safe: non-finite floats -> None (e.g. a tau bin no subject reached)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def boot_ci(values, n=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return [None, None]
    means = values[RNG.integers(0, len(values), (n, len(values)))].mean(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def paired(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    p = float(wilcoxon(values).pvalue) if len(values) >= 5 and np.any(values != 0) else None
    return dict(mean=float(values.mean()), ci=boot_ci(values), wilcoxon_p=p, n_subjects=int(len(values)),
                n_positive=int((values > 0).sum()))


# ================================================================ 1. build-up after a switch
def switches(labels128):
    """(sample, new side, previous change sample, next change sample) for every side change."""
    state = labels128
    known = state >= 0
    change = np.flatnonzero(known[1:] & known[:-1] & (state[1:] != state[:-1])) + 1
    bounds = np.r_[np.flatnonzero(known)[0], change, np.flatnonzero(known)[-1] + 1]
    return [(int(c), int(state[c]), int(bounds[i]), int(bounds[i + 2])) for i, c in enumerate(change)]


def build_up(data, labels128, group_folds, mixtures, device, run_dir):
    rows_out = {"head": [], "ridge_subject": []}
    win = 2 * FS
    for k, groups in enumerate(group_folds, 1):
        fold = {split: np.flatnonzero(np.isin(mixtures, ids)) for split, ids in groups.items()}
        rows = {split: torch.from_numpy(ids) for split, ids in fold.items()}
        scale = torch.from_numpy(np.load(ROOT / f"results/direction_aad/grouped_5fold_seed42/fold_{k:02d}/channel_scales.npy")
                                 ).to(device)
        model = TrackHead(len(data["subject_names"])).to(device)
        state = torch.load(run_dir / f"fold_{k:02d}/track.pt", map_location=device, weights_only=True)["model"]
        model.load_state_dict(state)
        sources = {"head": (reconstruct(model, data, rows["test"], scale, 8), speech_embeddings(model, data),
                            model.weights().detach().cpu())}
        ridge, s_env = ridge_baseline(data, rows, scale, model.lags, 8, device)
        sources["ridge_subject"] = (ridge["ridge_subject"]["test"]["normal"], s_env, torch.ones(1))
        for name, (r_by_row, s_all, w) in sources.items():
            for row in fold["test"].tolist():
                r = r_by_row[row]
                T = r.shape[-1]
                s = s_all[int(data["mix_idx"][row])][..., :T]
                starts, ends, meta = [], [], []
                for c, new, prev_c, next_c in switches(labels128[row]):
                    f0, lo, hi = c // 2, prev_c // 2, min(next_c // 2, T)
                    for tau in TAUS:
                        a = f0 + tau * FS
                        b = a + win
                        ok = (a >= lo and b <= f0) if tau < 0 else (a >= f0 and b <= hi)
                        if ok and a >= 0 and b <= T:
                            starts.append(a)
                            ends.append(b - 1)
                            meta.append((tau, new))
                if not starts:
                    continue
                sc = span_scores(r, s, w, starts, ends).numpy()
                for j, (tau, new) in enumerate(meta):
                    rows_out[name].append((data["subjects"][row], int(tau), bool(sc[new, j] > sc[1 - new, j])))
        print(f"build-up: fold {k} done", flush=True)

    result = {}
    for name, entries in rows_out.items():
        subj = np.array([e[0] for e in entries])
        tau = np.array([e[1] for e in entries])
        ok = np.array([e[2] for e in entries])
        names = np.unique(subj)
        curve = {}
        for t in TAUS:
            per = [ok[(subj == s) & (tau == t)].mean() for s in names if np.any((subj == s) & (tau == t))]
            curve[int(t)] = dict(n=int((tau == t).sum()), pooled=float(ok[tau == t].mean()),
                                 mean_subject=float(np.mean(per)), ci=boot_ci(per))

        def acc(s, lo, hi):
            m = (subj == s) & (tau >= lo) & (tau <= hi)
            return ok[m].mean() if m.any() else np.nan

        early = np.array([acc(s, 0, 2) for s in names])
        late = np.array([acc(s, 6, 12) for s in names])
        result[name] = dict(curve=curve, late_minus_early=paired(late - early),
                            early_0_2s=float(np.nanmean(early)), late_6_12s=float(np.nanmean(late)))
    return result


# ================================================================ 2. per-ear hemispheric pattern
def lagged_env(env, lags):                                  # (T,) -> (T, lags + 1), x[t, l] = env[t - l]
    out = np.zeros((len(env), lags + 1), dtype=np.float64)
    for l in range(lags + 1):
        out[l:, l] = env[:len(env) - l]
    return out


def per_ear(data, recordings, signals, lags=32, lam=1.0):
    sos = butter(2, [1, 8], btype="band", fs=128, output="sos")
    left = np.array(NC.LEFT_IDX)
    right = np.array(NC.RIGHT_IDX)
    tpairs = [i for i, li in enumerate(left) if NC.CHANNELS[li] in TEMPORAL_PAIRS]
    out = {"ear": {"L": [], "R": [], "L_temporal": [], "R_temporal": []},
           "attention": {"att": [], "unatt": []}}
    by_subject = {}
    for row, rec in enumerate(recordings):
        by_subject.setdefault(rec["subject"], []).append(row)
    for subject in sorted(by_subject):
        rows = by_subject[subject]
        mix = np.array([int(data["mix_idx"][r]) for r in rows])
        prepared = []
        for r in rows:
            eeg = sosfiltfilt(sos, signals[r].numpy().astype(np.float64), axis=0)
            eeg = eeg[: 2 * (len(eeg) // 2)].reshape(-1, 2, eeg.shape[1]).mean(1)            # (3840, 62) at 64 Hz
            eeg = (eeg - eeg.mean(0)) / (eeg.std(0) + 1e-8)
            env = data["audio"][int(data["mix_idx"][r]), :, 0].numpy().astype(np.float64)  # (2, 3840) left, right
            lab = data["labels"][r].numpy()
            att = np.where(lab == 1, env[1], env[0])
            unatt = np.where(lab == 1, env[0], env[1])
            prepared.append(dict(eeg=eeg, ear=[lagged_env(env[0], lags), lagged_env(env[1], lags)],
                                 attn=[lagged_env(att, lags), lagged_env(unatt, lags)], known=lab >= 0))
        r_ear = np.zeros((2, 62))
        r_att = np.zeros((2, 62))
        for half in (0, 1):
            train = [p for p, m in zip(prepared, mix) if m % 2 == half]
            test = [p for p, m in zip(prepared, mix) if m % 2 != half]
            for key, target, use_known in (("ear", r_ear, False), ("attn", r_att, True)):
                xtx, xty = 0, 0
                for p in train:
                    sel = p["known"] if use_known else slice(None)
                    x = np.concatenate(p[key], 1)[sel]
                    xtx = xtx + x.T @ x
                    xty = xty + x.T @ p["eeg"][sel]
                w = np.linalg.solve(xtx + lam * np.trace(xtx) / len(xtx) * np.eye(len(xtx)), xty)   # (2(L+1), 62)
                n = lags + 1
                for stream in (0, 1):
                    preds, ys = [], []
                    for p in test:
                        sel = p["known"] if use_known else slice(None)
                        preds.append(p[key][stream][sel] @ w[stream * n:(stream + 1) * n])
                        ys.append(p["eeg"][sel])
                    pr, y = np.concatenate(preds), np.concatenate(ys)
                    pr = (pr - pr.mean(0)) / (pr.std(0) + 1e-12)
                    y = (y - y.mean(0)) / (y.std(0) + 1e-12)
                    target[stream] += (pr * y).mean(0) / 2
        for stream, name in ((0, "L"), (1, "R")):
            out["ear"][name].append(float(r_ear[stream, right].mean() - r_ear[stream, left].mean()))
            out["ear"][f"{name}_temporal"].append(float(r_ear[stream, right[tpairs]].mean() - r_ear[stream, left[tpairs]].mean()))
        out["attention"]["att"].append(float(r_att[0].mean()))
        out["attention"]["unatt"].append(float(r_att[1].mean()))
        print(f"per-ear: {subject} D_left_ear {out['ear']['L'][-1]:+.4f} D_right_ear {out['ear']['R'][-1]:+.4f} "
              f"r_att {r_att[0].mean():.4f} r_unatt {r_att[1].mean():.4f}", flush=True)
    e = out["ear"]
    return dict(
        note="D = mean prediction r over right-hemisphere minus left-hemisphere electrodes (27 mirrored pairs); "
             "contralateral dominance predicts D_left_ear > D_right_ear",
        D_left_ear=float(np.mean(e["L"])), D_right_ear=float(np.mean(e["R"])),
        left_minus_right_all=paired(np.array(e["L"]) - np.array(e["R"])),
        left_minus_right_temporal=paired(np.array(e["L_temporal"]) - np.array(e["R_temporal"])),
        r_attended=float(np.mean(out["attention"]["att"])), r_unattended=float(np.mean(out["attention"]["unatt"])),
        unattended_above_zero=paired(np.array(out["attention"]["unatt"])),
        attended_minus_unattended=paired(np.array(out["attention"]["att"]) - np.array(out["attention"]["unatt"])),
        per_subject=out)


# ================================================================ 3. switch-locked response vs repeat presses
def switch_erp(min_repeats=5, pre=1.0, post=1.5):
    sos = butter(2, [0.5, 20], btype="band", fs=128, output="sos")
    idx = {g: [NC.CHANNELS.index(c) for c in chans] for g, chans in GROUPS.items()}
    t = np.arange(-int(pre * 128), int(post * 128)) / 128
    base = (t >= -1.0) & (t < -0.7)
    per_subject = {}
    for n in range(1, 19):
        subject = f"S{n}"
        mat = loadmat(ROOT / f"dataset/eeg/{subject}/{subject}.mat", squeeze_me=True, struct_as_record=False)
        ev = np.asarray(mat["EEG_new"].event)
        eeg = load_eeg_mat(subject)                                         # (62, 7680, 60)
        typ, lat, trial = ev[:, 0].astype(str), ev[:, 1].astype(float), ev[:, 4].astype(int)
        epochs = {"switch": [], "repeat": [], "switch_to_left": [], "switch_to_right": []}
        for tr in np.unique(trial):
            keep = (trial == tr) & np.isin(typ, ["179", "184"])
            if not keep.any():
                continue
            kinds, times = typ[keep], np.round(lat[keep] - (tr - 1) * 7680 - 1).astype(int)
            x = sosfiltfilt(sos, eeg[:, :, tr - 1].astype(np.float64), axis=1)
            x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
            for j in range(1, len(kinds)):                                 # skip the first press (sound onset)
                c = times[j]
                a, b = c - int(pre * 128), c + int(post * 128)
                near = np.abs(np.delete(times, j) - c) < 128 * 1.5
                if a < 0 or b > x.shape[1] or near.any():
                    continue
                ep = x[:, a:b]
                ep = ep - ep[:, base].mean(1, keepdims=True)
                if kinds[j] == kinds[j - 1]:
                    epochs["repeat"].append(ep)
                else:
                    epochs["switch"].append(ep)
                    epochs["switch_to_left" if kinds[j] == "179" else "switch_to_right"].append(ep)
        per_subject[subject] = {k: (np.mean(v, 0), len(v)) for k, v in epochs.items() if v}
        print(f"switch ERP: {subject} switch {len(epochs['switch'])} repeat {len(epochs['repeat'])}", flush=True)

    def window_mean(erp, ch, lo, hi):
        m = (t >= lo) & (t < hi)
        return float(erp[ch][:, m].mean())

    out = {"n_events": {s: {k: v[1] for k, v in d.items()} for s, d in per_subject.items()}}
    usable = [s for s, d in per_subject.items() if "repeat" in d and d["repeat"][1] >= min_repeats]
    out["subjects_with_repeats"] = usable
    contrasts = {}
    for g, ch in idx.items():
        for wname, (lo, hi) in ERP_WINDOWS.items():
            sw = [window_mean(per_subject[s]["switch"][0], ch, lo, hi) for s in usable]
            rp = [window_mean(per_subject[s]["repeat"][0], ch, lo, hi) for s in usable]
            sw_all = [window_mean(d["switch"][0], ch, lo, hi) for d in per_subject.values()]
            contrasts[f"{g}|{wname}"] = dict(switch_minus_repeat=paired(np.array(sw) - np.array(rp)),
                                             switch_vs_baseline=paired(np.array(sw_all)))
    out["contrasts"] = contrasts
    c3, c4 = NC.CHANNELS.index("C3"), NC.CHANNELS.index("C4")
    po7, po8 = NC.CHANNELS.index("PO7"), NC.CHANNELS.index("PO8")
    lat_out = {}
    for name, (a, b) in (("C4_minus_C3", (c4, c3)), ("PO8_minus_PO7", (po8, po7))):
        for wname, (lo, hi) in ERP_WINDOWS.items():
            diff = [window_mean(d["switch_to_left"][0], [a], lo, hi) - window_mean(d["switch_to_left"][0], [b], lo, hi)
                    - window_mean(d["switch_to_right"][0], [a], lo, hi) + window_mean(d["switch_to_right"][0], [b], lo, hi)
                    for d in per_subject.values() if "switch_to_left" in d and "switch_to_right" in d]
            lat_out[f"{name}|{wname}"] = paired(np.array(diff))
    out["lateralized_left_minus_right_switch"] = lat_out
    gfp = [np.std(per_subject[s]["switch"][0] - per_subject[s]["repeat"][0], axis=0) for s in usable]
    out["gfp_switch_minus_repeat"] = dict(t=t[::8].round(3).tolist(), mean=np.mean(gfp, 0)[::8].round(4).tolist())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head-run", type=Path, default=ROOT / "results/direction_aad/track_head_infonce_5fold_seed42")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tests", nargs="*", default=["build_up", "per_ear", "switch_erp"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "summary.json"
    summary = json.loads(path.read_text()) if path.is_file() else {}
    device = torch.device(args.device)
    if {"build_up", "per_ear"} & set(args.tests):
        recordings, subjects, mixtures, data = load_data(SimpleNamespace(device=args.device, gpu_signals=False))
        labels128 = np.full((len(recordings), 7680), -1, dtype=np.int8)
        for i, rec in enumerate(recordings):
            for start, end, side in rec["segments"]:
                labels128[i, start:end] = side
        group_folds = json.loads((ROOT / "results/direction_aad/grouped_5fold_seed42/manifest.json").read_text())["folds"]
        if "build_up" in args.tests:
            summary["build_up"] = build_up(data, labels128, group_folds, mixtures, device, args.head_run)
            write_json(path, clean(summary))
        if "per_ear" in args.tests:
            summary["per_ear"] = per_ear(data, recordings, data["signals"])
            write_json(path, clean(summary))
    if "switch_erp" in args.tests:
        summary["switch_erp"] = switch_erp()
        write_json(path, clean(summary))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
