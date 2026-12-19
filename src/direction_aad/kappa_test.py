"""Evidence-accumulation kappa on AASD (CoupleFlow, Alavi & Williamson 2026, Prop. 3).

A linear backward model maps EEG at lags 0..0.5 s after the sound to the broadband speech envelope. It is
trained on the attended talker of the TRAIN-split stimuli, the ridge strength is picked on VAL, and it is
scored on the TEST attention segments (1 s dropped after every marker, segments >= 2 s).
  Way 1: kappa = dzeta * sqrt(f / 2), dzeta = atanh(r_att) - atanh(r_ign) per whole segment, f = 9.7 / s
  Way 2: accuracy of r_att > r_ign in non-overlapping windows of T s, fit Phi^-1(acc) = kappa * sqrt(T)
Models: per subject; pooled over the 18 subjects; leave-one-subject-out (LOSO).
Controls: lag control (EEG 0.5..0 s BEFORE the sound) and circular shift (reconstruction rolled >= 10 s).

EEG: cache/Encoder_NODE (0.5-32 Hz, per-trial z-scored, Euclidean-aligned) at 64 Hz, as CoupleFlow's pipeline.
Envelope: sum of the 8 band envelopes of cache/Encoder_NODE/env_feats.npz (|hilbert|^0.6, 100-4000 Hz),
band-passed 0.5-32 Hz, at 64 Hz.

Run from the project root:  .venv/bin/python src/direction_aad/kappa_test.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import norm, t as student_t

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "Encoder_NODE"
OUT = ROOT / "results" / "direction_aad" / "kappa"
FS = 64
POST = list(range(0, 32))            # EEG 0 .. 0.5 s after the sound
PRE = list(range(-32, 0))            # lag control: EEG 0.5 .. 0 s before the sound
F_EFF = 9.7                          # effective independent samples / s (CoupleFlow, fitted on 14 curves)
WINDOWS = (1, 2, 4, 8, 16)
TRIM, MIN_SEG = 1 * FS, 2 * FS
LAMS = 10.0 ** np.arange(-3, 5)
SUBJECTS = [f"S{i}" for i in range(1, 19)]
CLIP = 10.0
rng = np.random.default_rng(0)


def zs(x, axis=-1):
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + 1e-8)


def load():
    sos = butter(4, (0.5, 32.0), btype="band", fs=128, output="sos")
    envz = np.load(CACHE / "env_feats.npz")
    env = {int(k): zs(resample_poly(sosfiltfilt(sos, envz[k][:, :8].sum(1).astype(np.float64), axis=1),
                                    1, 2, axis=1)).astype(np.float32) for k in envz.files}
    listens = json.load(open(CACHE / "listens.json"))
    recs = []
    for s in SUBJECTS:
        eeg = np.load(CACHE / f"eeg_{s}.npy", mmap_mode="r")
        for L in listens:
            if L["subject"] != s or not L["segments"]:
                continue
            x = np.clip(np.asarray(eeg[L["trial"]], np.float64), -CLIP, CLIP)
            x = zs(resample_poly(x, 1, 2, axis=1)).T.astype(np.float32)          # (3840, 62)
            lab = np.full(len(x), -1, np.int8)
            segs = []
            for a, b, side in L["segments"]:
                a, b = a // 2, b // 2
                lab[a:b] = side
                if b - (a + TRIM) >= MIN_SEG:
                    segs.append((a + TRIM, b, side))
            recs.append(dict(subj=s, split=L["split"], eeg=x, lab=lab, env=env[L["trigger"]], segs=segs,
                             raw_segs=[(a // 2, b // 2, side) for a, b, side in L["segments"]],
                             mix=L["mix_file"], left_gender=L["left_gender"]))
    return recs


def design(x, lags):
    """(T, C) -> (T, C * len(lags)); row t holds x[t + l] for every lag l (zero outside the trial)."""
    T, C = x.shape
    out = np.zeros((T, len(lags), C), np.float32)
    for i, l in enumerate(lags):
        if l >= 0:
            out[:T - l, i] = x[l:]
        else:
            out[-l:, i] = x[:T + l]
    return out.reshape(T, -1)


def moments(rec, lags):
    X = design(rec["eeg"], lags).astype(np.float64)
    m = rec["lab"] >= 0
    y = rec["env"][rec["lab"][m], np.nonzero(m)[0]]                                  # attended envelope
    return X[m].T @ X[m], X[m].T @ y


class Ridge:
    def __init__(self, xtx, xty):
        self.d, self.V = np.linalg.eigh(xtx)
        self.b = self.V.T @ xty
        self.scale = np.trace(xtx) / len(xtx)

    def w(self, lam):
        return self.V @ (self.b / (self.d + lam * self.scale))


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def score(recon, rec, shift=0):
    """Per segment r with the attended and the ignored talker; per window T the decisions."""
    if shift:
        recon = np.roll(recon, shift)
    seg_rows, win = [], {T: [] for T in WINDOWS}
    for a, b, side in rec["segs"]:
        ra, ri = corr(recon[a:b], rec["env"][side, a:b]), corr(recon[a:b], rec["env"][1 - side, a:b])
        seg_rows.append(dict(r_att=ra, r_ign=ri, n=b - a, side=side, subj=rec["subj"]))
        for T in WINDOWS:
            for s in range(a, b - T * FS + 1, T * FS):
                e = slice(s, s + T * FS)
                win[T].append((corr(recon[e], rec["env"][side, e]) > corr(recon[e], rec["env"][1 - side, e]), side))
    return seg_rows, win


def evaluate(pairs, shift=False):
    """pairs: [(recon, rec)] -> Way 1, Way 2 and per-side numbers."""
    segs, win = [], {T: [] for T in WINDOWS}
    for recon, rec in pairs:
        sh = int(rng.integers(10 * FS, len(recon) - 10 * FS)) if shift else 0
        s, w = score(recon, rec, sh)
        segs += s
        for T in WINDOWS:
            win[T] += w[T]
    n = np.array([s["n"] for s in segs], float)
    za = np.arctanh([s["r_att"] for s in segs])
    zi = np.arctanh([s["r_ign"] for s in segs])
    side = np.array([s["side"] for s in segs])
    dz = float(np.average(za - zi, weights=n))
    out = dict(n_segments=len(segs), r_att=float(np.tanh(np.average(za, weights=n))),
               r_ign=float(np.tanh(np.average(zi, weights=n))), dzeta=dz, kappa_way1=dz * np.sqrt(F_EFF / 2),
               r_left_talker=float(np.tanh(np.average(np.where(side == 0, za, zi), weights=n))),
               r_right_talker=float(np.tanh(np.average(np.where(side == 0, zi, za), weights=n))))
    acc, num, den = {}, 0.0, 0.0
    for T in WINDOWS:
        d = np.array([c for c, _ in win[T]], float)
        sd = np.array([s for _, s in win[T]])
        if len(d) < 50:
            continue
        p = float(np.clip(d.mean(), 1e-3, 1 - 1e-3))
        acc[T] = dict(acc=p, n=len(d), att_left=float(d[sd == 0].mean()), att_right=float(d[sd == 1].mean()),
                      pred_way1=float(norm.cdf(dz * np.sqrt(max(F_EFF * T - 3, 0) / 2))))
        num += np.sqrt(T) * norm.ppf(p) * len(d)
        den += T * len(d)
    out["windows"] = acc
    out["kappa_way2"] = num / den
    out["f_implied"] = 2 * (out["kappa_way2"] / dz) ** 2 if dz > 0 else None
    k = max(out["kappa_way2"], 1e-6)
    out["T95_s"] = (norm.ppf(0.95) / k) ** 2 if out["kappa_way2"] > 0 else None
    return out


def pick(recon_of, name, val_recs):
    """Index of the ridge strength with the best mean attended-segment r on val_recs."""
    r = np.zeros(len(LAMS))
    for rec in val_recs:
        R = recon_of[id(rec)][name]
        for a, b, side in rec["segs"]:
            r += [corr(R[a:b, j], rec["env"][side, a:b]) for j in range(len(LAMS))]
    return int(np.argmax(r))


def run(recs, lags, tag):
    print(f"\n== {tag}", flush=True)
    tr = {}
    for s in SUBJECTS:
        xtx, xty = 0.0, 0.0
        for rec in recs:
            if rec["subj"] == s and rec["split"] == "train":
                a, b = moments(rec, lags)
                xtx, xty = xtx + a, xty + b
        tr[s] = (xtx, xty)
    xtx = sum(tr[s][0] for s in SUBJECTS)
    xty = sum(tr[s][1] for s in SUBJECTS)
    models = {("pool",): Ridge(xtx, xty)}
    for s in SUBJECTS:
        models[("subj", s)] = Ridge(*tr[s])
        models[("loso", s)] = Ridge(xtx - tr[s][0], xty - tr[s][1])
    names = list(models)
    W = np.concatenate([np.stack([models[n].w(l) for l in LAMS], 1) for n in names], 1).astype(np.float32)
    print(f"   {len(names)} models fitted", flush=True)
    recon_of = {}
    for rec in recs:
        if rec["split"] in ("val", "test"):
            Y = design(rec["eeg"], lags) @ W
            recon_of[id(rec)] = {n: Y[:, i * len(LAMS):(i + 1) * len(LAMS)] for i, n in enumerate(names)}
    val = [r for r in recs if r["split"] == "val"]
    test = [r for r in recs if r["split"] == "test"]
    res = {}

    pairs, per_subj = [], {}
    for s in SUBJECTS:
        n = ("subj", s)
        j = pick(recon_of, n, [r for r in val if r["subj"] == s])
        p = [(recon_of[id(r)][n][:, j], r) for r in test if r["subj"] == s]
        pairs += p
        per_subj[s] = dict(lam=float(LAMS[j]), **{k: v for k, v in evaluate(p).items() if k != "windows"})
    res["per_subject"] = evaluate(pairs)
    res["per_subject_null_shift"] = evaluate(pairs, shift=True)
    dzs = np.array([per_subj[s]["dzeta"] for s in SUBJECTS])
    half = student_t.ppf(0.975, len(dzs) - 1) * dzs.std(ddof=1) / np.sqrt(len(dzs))
    res["per_subject_dzeta_mean_ci95"] = [float(dzs.mean() - half), float(dzs.mean()), float(dzs.mean() + half)]
    res["per_subject_kappa_way1_ci95"] = [float(x * np.sqrt(F_EFF / 2)) for x in res["per_subject_dzeta_mean_ci95"]]
    res["subjects"] = per_subj

    j = pick(recon_of, ("pool",), val)
    res["pooled"] = dict(lam=float(LAMS[j]), **evaluate([(recon_of[id(r)][("pool",)][:, j], r) for r in test]))
    pairs = []
    for s in SUBJECTS:
        n = ("loso", s)
        j = pick(recon_of, n, [r for r in val if r["subj"] != s])
        pairs += [(recon_of[id(r)][n][:, j], r) for r in test if r["subj"] == s]
    res["loso"] = evaluate(pairs)
    return res


def show(tag, r):
    w = r["windows"]
    accs = "  ".join(f"{T}s {w[T]['acc'] * 100:5.1f}" for T in WINDOWS if T in w)
    print(f"{tag:28s} r_att {r['r_att']:+.3f}  r_ign {r['r_ign']:+.3f}  kappa1 {r['kappa_way1']:+.3f}  "
          f"kappa2 {r['kappa_way2']:+.3f} | {accs}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = load()
    print(f"{len(recs)} labelled listens, {sum(len(r['segs']) for r in recs if r['split'] == 'test')} test segments")
    res = {"post": run(recs, POST, "EEG after the sound (0-0.5 s)"),
           "pre_lag_control": run(recs, PRE, "lag control (EEG before the sound)")}
    res["settings"] = dict(fs=FS, lags_post_s=[0, 0.5], f_eff=F_EFF, trim_s=TRIM / FS, min_seg_s=MIN_SEG / FS,
                           windows_s=list(WINDOWS), band_hz=[0.5, 32])
    with open(OUT / "summary.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print()
    for v in ("post", "pre_lag_control"):
        for k in ("per_subject", "per_subject_null_shift", "pooled", "loso"):
            if k in res[v]:
                show(f"{v[:4]} {k}", res[v][k])
    p = res["post"]
    print(f"\nper-subject kappa (way 1) 95% CI over subjects: {p['per_subject_kappa_way1_ci95']}")
    for k in ("per_subject", "pooled", "loso"):
        r = p[k]
        print(f"{k:12s} r with left talker {r['r_left_talker']:+.3f}, right talker {r['r_right_talker']:+.3f}; "
              f"acc 4 s attend-left {r['windows'][4]['att_left'] * 100:.1f} / attend-right "
              f"{r['windows'][4]['att_right'] * 100:.1f}; f implied {r['f_implied']}")
    print(f"\n-> {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
