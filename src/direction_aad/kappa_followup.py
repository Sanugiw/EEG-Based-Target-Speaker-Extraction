"""Follow-ups to kappa_test.py on the same linear backward decoders (per subject and LOSO).

A. Switch lag. 2 s windows centred tau s after every switch marker (first marker excluded), tau = -6 .. +12 s,
   scored against the talker attended AFTER the marker: dzeta = atanh r(new) - atanh r(old), kappa, accuracy.
   Where the curve crosses zero is when the EEG's tracking actually moves to the new talker.
B. Splits of kappa (segments, 1 s and 3 s after each marker dropped): stimulus file set (mix_001-030 with the quieter
   females vs mix_031-060), attended gender, attended ear.
C. Evidence sum. With the switch times known, the only unknown of a trial is which talker it starts with. Sum the
   per-segment evidence atanh r(L) - atanh r(R), sign flipped at every switch, over the first T s after the first
   marker, and pick the starting talker. Scored as the share of labelled samples given the right talker, with:
     oracle   the marker times;
     delayed  every switch seen 1.5 s late (NODE_V2's switch latency);
     noisy    delayed, 30 % of switches missed, and false switches at 1 per 30 s.
   Predicted for the oracle: Phi(kappa sqrt(T_used)).

Moments of the training data are cached in cache/direction_aad/kappa_moments.npz (~600 MB) on the first run.
Run from the project root:  .venv/bin/python src/direction_aad/kappa_followup.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kappa_test as K  # noqa: E402

ROOT = K.ROOT
MOM = ROOT / "cache" / "direction_aad" / "kappa_moments.npz"
OUT = ROOT / "results" / "direction_aad" / "kappa_followup"
FS, F_EFF = K.FS, K.F_EFF
TAUS = np.arange(-6.0, 12.01, 0.5)
HORIZONS = (2, 5, 10, 20, 30, 45, 60)
rng = np.random.default_rng(0)


def kappa_of(dz):
    return dz * np.sqrt(F_EFF / 2)


def get_moments(recs):
    if MOM.exists():
        z = np.load(MOM)
        return {s: (z[f"{s}_xtx"], z[f"{s}_xty"]) for s in K.SUBJECTS}
    tr = {}
    for s in K.SUBJECTS:
        xtx, xty = 0.0, 0.0
        for rec in recs:
            if rec["subj"] == s and rec["split"] == "train":
                a, b = K.moments(rec, K.POST)
                xtx, xty = xtx + a, xty + b
        tr[s] = (xtx, xty)
        print(f"   moments {s}", flush=True)
    MOM.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MOM, **{f"{s}_xtx": tr[s][0] for s in K.SUBJECTS}, **{f"{s}_xty": tr[s][1] for s in K.SUBJECTS})
    return tr


def reconstructions(recs, tr):
    """-> {'subj': {id(rec): recon}, 'loso': {...}} for the test records, ridge strength picked on val."""
    xtx = sum(tr[s][0] for s in K.SUBJECTS)
    xty = sum(tr[s][1] for s in K.SUBJECTS)
    val = [r for r in recs if r["split"] == "val"]
    test = [r for r in recs if r["split"] == "test"]
    out = {"subj": {}, "loso": {}}
    for s in K.SUBJECTS:
        for kind, model, vset in (("subj", K.Ridge(*tr[s]), [r for r in val if r["subj"] == s]),
                                  ("loso", K.Ridge(xtx - tr[s][0], xty - tr[s][1]),
                                   [r for r in val if r["subj"] != s])):
            W = np.stack([model.w(l) for l in K.LAMS], 1).astype(np.float32)
            score = np.zeros(len(K.LAMS))
            for r in vset:
                R = K.design(r["eeg"], K.POST) @ W
                for a, b, side in r["segs"]:
                    score += [K.corr(R[a:b, j], r["env"][side, a:b]) for j in range(len(K.LAMS))]
            w = W[:, int(np.argmax(score))]
            for r in test:
                if r["subj"] == s:
                    out[kind][id(r)] = K.design(r["eeg"], K.POST) @ w
        print(f"   decoders {s}", flush=True)
    return out


def dz(recon, env, a, b, side):
    return np.arctanh(K.corr(recon[a:b], env[side, a:b])) - np.arctanh(K.corr(recon[a:b], env[1 - side, a:b]))


def switches(rec):
    """Merged segments (consecutive markers to the same ear joined) -> list of (start, end, side)."""
    segs = []
    for a, b, side in rec["raw_segs"]:
        if segs and segs[-1][2] == side:
            segs[-1] = (segs[-1][0], b, side)
        else:
            segs.append((a, b, side))
    return segs


# ---------------------------------------------------------------- A. switch lag
def switch_lag(test, recon):
    half = FS
    rows = {t: [] for t in TAUS}
    for rec in test:
        R, segs = recon[id(rec)], switches(rec)
        for i in range(1, len(segs)):
            t0, new = segs[i][0], segs[i][2]
            lo, hi = segs[i - 1][0], segs[i][1]                  # previous segment start .. this segment end
            for tau in TAUS:
                c = t0 + int(round(tau * FS))
                a, b = c - half, c + half
                if a >= lo and b <= hi:
                    rows[tau].append(dz(R, rec["env"], a, b, new))
    out = []
    for tau in TAUS:
        d = np.array(rows[tau])
        out.append(dict(tau=float(tau), n=len(d), dzeta=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                        kappa=float(kappa_of(d.mean())), acc_new=float((d > 0).mean())))
    return out


# ---------------------------------------------------------------- B. splits
def splits(test, recon, trim_s):
    groups = {}
    for rec in test:
        R = recon[id(rec)]
        fileset = "mix_001-030" if int(rec["mix"][4:7]) <= 30 else "mix_031-060"
        for a, b, side in rec["raw_segs"]:
            a += int(trim_s * FS)
            if b - a < 2 * FS:
                continue
            gender = rec["left_gender"] if side == 0 else ("female" if rec["left_gender"] == "male" else "male")
            d, n = dz(R, rec["env"], a, b, side), b - a
            for key in ("all", f"files {fileset}", f"attended {gender}", f"attended {'left' if side == 0 else 'right'}",
                        f"{fileset}, attended {gender}"):
                groups.setdefault(key, []).append((d, n))
    out = {}
    for key, v in sorted(groups.items()):
        d, n = np.array(v).T
        m = np.average(d, weights=n)
        out[key] = dict(n_segments=len(d), dzeta=float(m), kappa=float(kappa_of(m)),
                        seg_acc=float((d > 0).mean()))
    return out


# ---------------------------------------------------------------- C. evidence sum
def perturb(segs, n_total, delay_s, miss, false_per_s):
    """Switch times as a detector would give them -> list of boundaries (samples) after the first marker."""
    t = [a for a, _, _ in segs[1:]]
    t = [x + int(delay_s * FS) for x in t if rng.random() >= miss]
    start = segs[0][0]
    n_false = rng.poisson(false_per_s * (n_total - start) / FS)
    t += list(rng.integers(start, n_total, n_false))
    return sorted(x for x in t if start < x < n_total)


def evidence_sum(test, recon, mode, trim_s=1.0):
    """Share of labelled samples given the right talker, per horizon T (s after the first marker)."""
    delay, miss, fr = dict(oracle=(0, 0, 0), delayed=(1.5, 0, 0), noisy=(1.5, 0.3, 1 / 30))[mode]
    res = {T: [] for T in HORIZONS}
    used = {T: [] for T in HORIZONS}
    for rec in test:
        R, segs = recon[id(rec)], switches(rec)
        n = len(R)
        start = segs[0][0]
        bounds = perturb(segs, n, delay, miss, fr)
        edges = [start] + bounds + [n]
        # hypothesis "starts left": talker of piece k is k % 2 (0 = left)
        hyp = np.full(n, -1, np.int8)
        for k in range(len(edges) - 1):
            hyp[edges[k]:edges[k + 1]] = k % 2
        lab = rec["lab"]
        for T in HORIZONS:
            stop = min(n, start + T * FS)
            score, n_used = 0.0, 0
            for k in range(len(edges) - 1):
                a, b = edges[k] + (int(trim_s * FS) if k else 0), min(edges[k + 1], stop)
                if b - a < FS:
                    continue
                d = dz(R, rec["env"], a, b, 0)                   # >0 : left talker tracked better
                score += (1 if k % 2 == 0 else -1) * d * (b - a)
                n_used += b - a
            first = 0 if score > 0 else 1 if score < 0 else int(rng.integers(2))
            talker = np.where(hyp == 0, first, 1 - first)
            m = lab >= 0
            res[T].append(((talker[m] == lab[m]).sum(), m.sum()))
            used[T].append(n_used / FS)
    out = {}
    for T in HORIZONS:
        c, t = np.array(res[T]).sum(0)
        out[T] = dict(acc=float(c / t), mean_seconds_used=float(np.mean(used[T])))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = K.load()
    test = [r for r in recs if r["split"] == "test"]
    tr = get_moments(recs)
    rec_of = reconstructions(recs, tr)
    res = {}
    for kind in ("subj", "loso"):
        R = rec_of[kind]
        res[kind] = dict(switch_lag=switch_lag(test, R),
                         splits_trim1=splits(test, R, 1.0), splits_trim3=splits(test, R, 3.0),
                         evidence={m: evidence_sum(test, R, m) for m in ("oracle", "delayed", "noisy")},
                         evidence_oracle_trim3=evidence_sum(test, R, "oracle", 3.0))
    with open(OUT / "summary.json", "w") as f:
        json.dump(res, f, indent=1, default=float)

    for kind, name in (("subj", "PER-SUBJECT decoders"), ("loso", "LOSO decoders")):
        r = res[kind]
        print(f"\n===== {name}")
        print("A. switch lag: tau (s) | dzeta vs new talker (se) | kappa | acc new")
        for row in r["switch_lag"]:
            if row["tau"] % 1 == 0:
                print(f"   {row['tau']:+5.1f}  {row['dzeta']:+.3f} ({row['se']:.3f})  {row['kappa']:+.3f}  "
                      f"{row['acc_new'] * 100:5.1f}  n={row['n']}")
        for trim in ("splits_trim1", "splits_trim3"):
            print(f"B. {trim}:")
            for key, v in r[trim].items():
                print(f"   {key:36s} kappa {v['kappa']:+.3f}  segs {v['n_segments']:4d}  seg acc {v['seg_acc'] * 100:5.1f}")
        print("C. evidence sum, share of samples with the right talker (horizon after first marker):")
        print("   T (s)   " + "  ".join(f"{T:>6d}" for T in HORIZONS))
        for mode, v in list(r["evidence"].items()) + [("oracle, trim 3 s", r["evidence_oracle_trim3"])]:
            print(f"   {mode:16s}" + "  ".join(f"{v[T]['acc'] * 100:6.1f}" for T in HORIZONS))
        k = 0.107 if kind == "subj" else 0.043
        print("   predicted       " + "  ".join(
            f"{norm.cdf(k * np.sqrt(r['evidence']['oracle'][T]['mean_seconds_used'])) * 100:6.1f}" for T in HORIZONS))
    print(f"\n-> {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
