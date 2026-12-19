"""Go / no-go for matching ideas A and B: does EEG band *power* track the attended talker better than the
phase-locked 1-8 Hz response?

Same protocol as ling_test: per subject, 2-fold by mixture parity, ridge strength chosen by an inner mixture split;
two-talker forward model [attended, unattended] -> held-out r of each talker's part (mean over targets), and an
attended-only forward model -> pick-the-talker in held-out 4 / 8 / 16 s windows with purity >= 0.8.
Speech per talker: broadband envelope + onset envelope (track_audio's definition).

  condition      EEG target                                     speech             rate    lags
  phase_1_8      waveform 0.5-8 Hz (= ling_test env baseline)    1-8 Hz             64 Hz   0-0.8 s
  gamma_1_8      B: log 30-45 Hz power, 1-8 Hz                   1-8 Hz             64 Hz   0-0.8 s
  phase_slow     rate control: waveform 0.2-2 Hz                 0.2-2 Hz           16 Hz   0-2.5 s
  theta_slow     A: log 4-8 Hz power, 0.2-2 Hz                   0.2-2 Hz           16 Hz   0-2.5 s
  alpha_slow     A: log 8-13 Hz power, 0.2-2 Hz                  0.2-2 Hz           16 Hz   0-2.5 s
  gamma_slow     B: log 30-45 Hz power, 0.2-2 Hz                 0.2-2 Hz           16 Hz   0-2.5 s
  alpha_mirror   A side-aligned: alpha_slow with hemispheres mirrored so the (hypothesised) talker's ear is
                 always on the right
  alpha_li       A, Woestmann-style: posterior alpha lateralization, ipsilateral minus contralateral to the
                 (hypothesised) talker's ear, mean over the parieto-occipital pairs (P, PO, O, CB); one target

Side-aligned conditions use the true side for r_att / r_unatt and the hypothesised talker's side for decoding.
An attention-independent contralateral response then fits both hypotheses equally, and the Pearson r inside a
window removes the sustained side-specific mean, so only fluctuations that follow one talker can decide.

Run from the project root:  PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.power_test [--subjects S1 S2]
Output: results/direction_aad/power_test/summary.json
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt

from src.NODE_V2 import config as NC
from src.direction_aad.benchmark import write_json
from src.direction_aad.dasf_checks import clean, paired
from src.direction_aad.ling_test import ridge
from src.direction_aad.track_audio import FRAMES, HOP, N_FFT, SR
from src.direction_aad.track_head import load_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/direction_aad/power_test/summary.json"
SLOW_CACHE = ROOT / "cache/direction_aad/raw_envelopes.npz"
AUDIO_DIR = ROOT / "dataset/audio"
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
WINDOWS = (4, 8, 16)
SPEECH = {"fast": (64, 52), "slow": (16, 41)}                 # rate (Hz), number of lags (0 .. lags-1 frames)
BANDS = {"theta": (4, 8), "alpha": (8, 13), "gamma": (30, 45)}
POST_L = [i for i in NC.LEFT_IDX if NC.CHANNELS[i].startswith(("P", "O", "CB"))]
POST_R = [NC.MIRROR_PERM[i] for i in POST_L]
CONDITIONS = {                                                # name: (EEG target, speech, side handling)
    "phase_1_8": ("phase_fast", "fast", None),
    "gamma_1_8": ("gamma_fast", "fast", None),
    "phase_slow": ("phase_slow", "slow", None),
    "theta_slow": ("theta_slow", "slow", None),
    "alpha_slow": ("alpha_slow", "slow", None),
    "gamma_slow": ("gamma_slow", "slow", None),
    "alpha_mirror": ("alpha_slow", "slow", "mirror"),
    "alpha_li": ("alpha_li", "slow", "sign"),
}
BASELINE = {"fast": "phase_1_8", "slow": "phase_slow"}


# ================================================================ features
def bandpass(x, lo, hi, fs, order=2):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0)


def down(x, k):                                               # average k consecutive samples (after low-passing)
    return x[: k * (len(x) // k)].reshape(-1, k, *x.shape[1:]).mean(1)


def z(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def raw_envelopes(mix_names):
    """Unfiltered broadband + onset envelope per ear at 64 Hz (track_audio's STFT): {mix: (2 ears, 2, FRAMES)}."""
    if SLOW_CACHE.is_file():
        cached = np.load(SLOW_CACHE)
        if set(mix_names) <= set(cached.keys()):
            return {m: cached[m] for m in mix_names}
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    band = (freqs >= 100) & (freqs < 4000)
    idx = np.arange(FRAMES)[:, None] * HOP + np.arange(N_FFT)[None]
    out = {}
    for m in mix_names:
        wav, sr = sf.read(AUDIO_DIR / m.replace("mix_", "mixed_"), dtype="float32")
        if sr != SR or wav.shape[1] != 2:
            raise ValueError(f"{m}: expected 16 kHz stereo")
        ears = []
        for ch in (0, 1):
            x = np.pad(wav[:, ch].astype(np.float64), (N_FFT // 2, N_FFT // 2))
            env = (np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 0.6)[:, band].sum(1)
            ears.append(np.stack([env, np.maximum(np.diff(env, prepend=env[:1]), 0)]))
        out[m] = np.stack(ears).astype(np.float32)
    SLOW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SLOW_CACHE, **out)
    return out


def speech_features(raw, cached):
    """raw (2 ears, 2, FRAMES) -> {"fast": (2, 2, 3840), "slow": (2, 2, 960)}; fast is checked against the cache."""
    fast = z(bandpass(raw.transpose(2, 0, 1), 1, 8, 64)).transpose(1, 2, 0)
    for ear in (0, 1):
        for f in (0, 1):                                      # cached = track_audio features 0, 9
            r = np.corrcoef(fast[ear, f], cached[ear, f])[0, 1]
            if r < 0.99:
                raise ValueError(f"recomputed envelope differs from track_audio.npz (r = {r:.3f})")
    slow = z(down(bandpass(raw.transpose(2, 0, 1), 0.2, 2, 64), 4)).transpose(1, 2, 0)
    return {"fast": fast, "slow": slow}


def eeg_targets(raw):
    """raw (7680, 62) at 128 Hz -> {target: (T, channels)} at the target's rate, z-scored per channel."""
    t = {"phase_fast": z(down(bandpass(raw, 0.5, 8, 128), 2)),
         "phase_slow": z(down(bandpass(raw, 0.2, 2, 128), 8))}
    for name, (lo, hi) in BANDS.items():
        logp = np.log(np.abs(hilbert(bandpass(raw, lo, hi, 128, order=4), axis=0)) ** 2 + 1e-12)
        t[f"{name}_slow"] = down(bandpass(logp, 0.2, 2, 128), 8)
        if name == "gamma":
            t["gamma_fast"] = z(down(bandpass(logp, 1, 8, 128), 2))
    t["alpha_li"] = z((t["alpha_slow"][:, POST_R] - t["alpha_slow"][:, POST_L]).mean(1, keepdims=True))
    for name in BANDS:
        t[f"{name}_slow"] = z(t[f"{name}_slow"])
    return t


def lagged(f, lags):                                          # (F, T) -> (T, F * lags), x[t] = f[:, t - lag]
    F_, T = f.shape
    out = np.zeros((T, F_, lags))
    for l in range(lags):
        out[l:, :, l] = f[:, :T - l].T
    return out.reshape(T, -1)


def prepare(rows, data, envs, audio_cache, mix_names):
    recs = []
    for r in rows:
        m = int(data["mix_idx"][r])
        sp = speech_features(envs[mix_names[m]], audio_cache[mix_names[m]][:, [0, 9]])
        tg = eeg_targets(data["signals"][r].numpy().astype(np.float64))
        eeg = {}
        for c, (target, _, side) in CONDITIONS.items():
            y = tg[target]                                     # index 0: hypothesis "left-ear talker"
            eeg[c] = (y[:, NC.MIRROR_PERM], y) if side == "mirror" else (-y, y) if side == "sign" else (y, y)
        lab = data["labels"][r].numpy()
        recs.append(dict(mix=m, eeg=eeg, lab={"fast": lab, "slow": lab[::4]},
                         speech={k: [lagged(v[ear], SPEECH[k][1]) for ear in (0, 1)] for k, v in sp.items()}))
    return recs


# ================================================================ forward models
def corr_per_col(a, b):
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    return (a * b).mean(0)


def att_unatt(rec, c):
    sp = CONDITIONS[c][1]
    lab = rec["lab"][sp]
    known, one = lab >= 0, (lab == 1)[:, None]
    s0, s1 = rec["speech"][sp]
    y0, y1 = rec["eeg"][c]
    return (np.where(one, s1, s0)[known], np.where(one, s0, s1)[known], np.where(one, y1, y0)[known])


def moments(recs, c, mode):
    xtx = xty = 0
    for rec in recs:
        a, u, y = att_unatt(rec, c)
        x = np.concatenate([a, u], 1) if mode == "two" else a
        xtx, xty = xtx + x.T @ x, xty + x.T @ y
    return xtx, xty


def choose_lambda(train, c):
    halves = ([r for r in train if (r["mix"] // 2) % 2 == 0], [r for r in train if (r["mix"] // 2) % 2 == 1])
    scores = np.zeros(len(LAMBDAS))
    for tr, te in (halves, halves[::-1]):
        xtx, xty = moments(tr, c, "att")
        held = [att_unatt(r, c) for r in te]
        x, y = np.concatenate([h[0] for h in held]), np.concatenate([h[2] for h in held])
        for j, lam in enumerate(LAMBDAS):
            scores[j] += corr_per_col(x @ ridge(xtx, xty, lam), y).mean()
    return LAMBDAS[int(np.argmax(scores))]


def evaluate(train, test, c):
    lam = choose_lambda(train, c)
    w2 = ridge(*moments(train, c, "two"), lam)
    n = w2.shape[0] // 2
    held = [att_unatt(rec, c) for rec in test]
    y = np.concatenate([h[2] for h in held])
    r_att = corr_per_col(np.concatenate([h[0] for h in held]) @ w2[:n], y)
    r_unatt = corr_per_col(np.concatenate([h[1] for h in held]) @ w2[n:], y)
    w1 = ridge(*moments(train, c, "att"), lam)
    sp = CONDITIONS[c][1]
    rate = SPEECH[sp][0]
    counts = {win: [0, 0] for win in WINDOWS}
    for rec in test:
        preds = [rec["speech"][sp][j] @ w1 for j in (0, 1)]
        lab = rec["lab"][sp]
        for win in WINDOWS:
            size = win * rate
            for s in range(0, len(lab) - size + 1, size):
                seg = lab[s:s + size]
                p0, p1 = (seg == 0).mean(), (seg == 1).mean()
                if max(p0, p1) < 0.8:
                    continue
                side = int(p1 > p0)
                rs = [corr_per_col(preds[j][s:s + size], rec["eeg"][c][j][s:s + size]).mean() for j in (0, 1)]
                counts[win][0] += 1
                counts[win][1] += int(rs[side] > rs[1 - side])
    return dict(lam=lam, r_att=r_att, r_unatt=r_unatt, decode={w: k[1] / max(k[0], 1) for w, k in counts.items()},
                n_windows={w: k[0] for w, k in counts.items()})


# ================================================================ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="*", help="default: all 18")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    recordings, subjects, mixtures, data = load_data(SimpleNamespace(device="cpu", gpu_signals=False))
    audio_cache = np.load(ROOT / "cache/direction_aad/track_audio.npz")
    mix_names = sorted(audio_cache.keys())
    envs = raw_envelopes(mix_names)
    audio_cache = {m: audio_cache[m] for m in mix_names}
    names = args.subjects or sorted(set(subjects), key=lambda s: int(s[1:]))
    per = {c: [] for c in CONDITIONS}
    topo = {c: [] for c, (t, _, _) in CONDITIONS.items() if t != "alpha_li"}
    for subject in names:
        rows = [i for i, rec in enumerate(recordings) if rec["subject"] == subject]
        recs = prepare(rows, data, envs, audio_cache, mix_names)
        for c in CONDITIONS:
            halves = [evaluate([r for r in recs if r["mix"] % 2 != h], [r for r in recs if r["mix"] % 2 == h], c)
                      for h in (0, 1)]
            r_att = np.mean([h["r_att"] for h in halves], 0)
            r_unatt = np.mean([h["r_unatt"] for h in halves], 0)
            res = dict(r_att=float(r_att.mean()), r_unatt=float(r_unatt.mean()),
                       decode={w: float(np.mean([h["decode"][w] for h in halves])) for w in WINDOWS},
                       n_windows={w: sum(h["n_windows"][w] for h in halves) for w in WINDOWS},
                       lam=[h["lam"] for h in halves])
            res["selectivity"] = (res["r_att"] - res["r_unatt"]) / (abs(res["r_att"]) + abs(res["r_unatt"]) + 1e-12)
            per[c].append(res)
            if c in topo:
                topo[c].append(np.stack([r_att, r_unatt]))
        print(f"{subject}: " + " | ".join(f"{c} {per[c][-1]['r_att']:.4f}/{per[c][-1]['r_unatt']:.4f} "
                                          f"d8 {per[c][-1]['decode'][8]:.2f}" for c in CONDITIONS), flush=True)

    summary = dict(conditions={c: dict(target=t, speech=s, side=side) for c, (t, s, side) in CONDITIONS.items()},
                   posterior_pairs=[(NC.CHANNELS[l], NC.CHANNELS[r]) for l, r in zip(POST_L, POST_R)],
                   subjects=names)
    for c in CONDITIONS:
        r = per[c]
        summary[c] = dict(
            r_attended=float(np.mean([x["r_att"] for x in r])), r_unattended=float(np.mean([x["r_unatt"] for x in r])),
            attended_minus_unattended=paired(np.array([x["r_att"] - x["r_unatt"] for x in r])),
            attended_above_zero=paired(np.array([x["r_att"] for x in r])),
            selectivity=paired(np.array([x["selectivity"] for x in r])),
            decoding={w: dict(mean=float(np.mean([x["decode"][w] for x in r])),
                              vs_chance=paired(np.array([x["decode"][w] - 0.5 for x in r])),
                              n_windows=int(sum(x["n_windows"][w] for x in r))) for w in WINDOWS})
        for base in sorted({"phase_1_8", BASELINE[CONDITIONS[c][1]]} - {c}):
            summary[c][f"minus_{base}"] = dict(
                att_minus_unatt=paired(np.array([(a["r_att"] - a["r_unatt"]) - (b["r_att"] - b["r_unatt"])
                                                 for a, b in zip(r, per[base])])),
                decoding={w: paired(np.array([a["decode"][w] - b["decode"][w] for a, b in zip(r, per[base])]))
                          for w in WINDOWS})
        if c in topo:
            t = np.stack(topo[c])                              # (subjects, 2, channels)
            d = t[:, 0] - t[:, 1]
            order = np.argsort(-d.mean(0))
            summary[c]["topography"] = dict(
                channels=NC.CHANNELS if t.shape[-1] == 62 else None,
                r_att=t[:, 0].mean(0).round(5).tolist(), r_unatt=t[:, 1].mean(0).round(5).tolist(),
                top5_att_minus_unatt={NC.CHANNELS[i]: paired(d[:, i]) for i in order[:5]})
    summary["per_subject"] = per
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, clean(summary))
    print(f"\n{'condition':13s} {'r_att':>7s} {'r_unatt':>7s} {'att-un':>7s} {'p':>6s} | "
          + " ".join(f"{w:>2d}s dec (p)  " for w in WINDOWS))
    for c in CONDITIONS:
        s = summary[c]
        d = s["attended_minus_unattended"]
        print(f"{c:13s} {s['r_attended']:7.4f} {s['r_unattended']:7.4f} {d['mean']:+7.4f} "
              f"{d['wilcoxon_p'] if d['wilcoxon_p'] is not None else float('nan'):6.3f} | "
              + " ".join(f"{s['decoding'][w]['mean']:.3f} ({s['decoding'][w]['vs_chance']['wilcoxon_p'] or float('nan'):.3f})"
                         for w in WINDOWS))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
