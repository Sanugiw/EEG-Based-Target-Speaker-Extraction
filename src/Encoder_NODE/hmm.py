"""HMM smoothing of the attention decisions of a trained Encoder_NODE run (no retraining).

    python hmm.py                        # gru_mel
    python hmm.py --runs gru_mel cde_env

The encoder gives a matching margin m = score(stream 0) - score(stream 1) every DEC_HOP_S (causal 1 s windows,
the same as evaluate.py's gate_window). A two-state HMM (state = attended stream) turns it into a decision:
  emission    m | state 0 ~ N(mu0, s), m | state 1 ~ N(mu1, s), fitted on VALIDATION; the log-likelihood ratio
              is scaled by beta (< 1), because overlapping windows make neighbouring margins share evidence
  transition  switch probability per step = DEC_HOP_S / mean dwell time
  filter      causal forward pass: usable in real time (the main number)
  smoother    forward-backward: uses the future, an offline upper bound
beta and the dwell time are picked on validation balanced gate accuracy, separately for filter and smoother;
test is only reported.

Baselines on the same test steps: gate_window (sign of the margin), gate_tracker (the trained tracker), and for
Sw-F1 a random switcher with the HMM's switch count (alternating sides at random times, 20 seeds).
Output: results/Encoder_NODE/hmm/<run>/summary.json
"""
import argparse
import json

import numpy as np
import torch

import config as C
from data import Store
from evaluate import find_checkpoint, gate_metrics, infer
from model import System

DWELLS_S = (2, 3, 5, 8, 12, 16, 24, 32)
BETAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
N_RANDOM = 20
OUT = C.OUT_DIR / "hmm"


def fit_emission(rows):
    """Gaussian class-conditionals of the margin on labelled steps (pooled sd)."""
    m = np.concatenate([r["margin"][r["valid"]] for r in rows])
    s = np.concatenate([(r["target"] < 0.5)[r["valid"]] for r in rows]).astype(int)   # 0 = stream 0 attended
    mu0, mu1 = m[s == 0].mean(), m[s == 1].mean()
    sd = np.sqrt((((m[s == 0] - mu0) ** 2).sum() + ((m[s == 1] - mu1) ** 2).sum()) / len(m))
    return dict(mu0=float(mu0), mu1=float(mu1), sd=float(sd))


def llr(margin, em):
    """log p(m | state 0) - log p(m | state 1)."""
    return ((margin - em["mu1"]) ** 2 - (margin - em["mu0"]) ** 2) / (2 * em["sd"] ** 2)


def forward(l, q):
    """Causal filter on per-step log-likelihood ratios l (N,) -> P(state 0 | m_1..n)."""
    p, out = 0.5, np.empty(len(l))
    for n in range(len(l)):
        p = p * (1 - q) + (1 - p) * q                       # predict
        lo = np.log(p / (1 - p)) + l[n]                     # update in log-odds
        p = 1 / (1 + np.exp(-np.clip(lo, -50, 50)))
        p = min(max(p, 1e-12), 1 - 1e-12)
        out[n] = p
    return out


def smooth(l, q):
    """Forward-backward -> P(state 0 | all margins)."""
    N = len(l)
    A = np.array([[1 - q, q], [q, 1 - q]])
    e = np.stack([1 / (1 + np.exp(-np.clip(l, -50, 50))), 1 / (1 + np.exp(np.clip(l, -50, 50)))], 1)  # ~ p(m|s)
    a, b = np.empty((N, 2)), np.ones((N, 2))
    a[0] = 0.5 * e[0]; a[0] /= a[0].sum()
    for n in range(1, N):
        a[n] = (a[n - 1] @ A) * e[n]; a[n] /= a[n].sum()
    for n in range(N - 2, -1, -1):
        b[n] = A @ (e[n + 1] * b[n + 1]); b[n] /= b[n].sum()
    post = a * b
    return post[:, 0] / post.sum(1)


def apply(rows, em, beta, dwell, mode):
    q = C.DEC_HOP_S / dwell
    out = []
    for r in rows:
        r2 = dict(r)
        l = beta * llr(r["margin"], em)
        r2["g"] = forward(l, q) if mode == "filter" else smooth(l, q)
        out.append(r2)
    return out


def random_switcher(rows, n_switches, seed):
    """Random gate with n_switches switches over all rows (sides alternate, random start)."""
    rng = np.random.default_rng(seed)
    total = sum(len(r["margin"]) for r in rows)
    p = n_switches / total
    out = []
    for r in rows:
        flips = rng.random(len(r["margin"])) < p
        side = (rng.integers(2) + np.cumsum(flips)) % 2
        r2 = dict(r)
        r2["g"] = (side == 0).astype(float)
        out.append(r2)
    return out


def brief(g):
    return dict(balanced=g["balanced"], right=g["right"], switch_f1=g["switch_f1"],
                latency_s=g["switch_latency_s"], n_pred=g["n_pred_switches"], n_true=g["n_true_switches"])


def run(name, device):
    path, _ = find_checkpoint(name, None)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    store = Store(ck.get("speech", "mel"))
    system = System(len(store.subjects), store.n_feat, ck["core"]).to(device)
    system.load_state_dict(ck["model"])
    val = infer(system, store, store.split("val"), device)
    test = infer(system, store, store.split("test"), device)
    em = fit_emission(val)

    res = dict(checkpoint=str(path), emission=em, grid={}, test={})
    res["test"]["window"] = brief(gate_metrics(test, "window"))
    res["test"]["tracker"] = brief(gate_metrics(test, "tracker"))
    for mode in ("filter", "smoother"):
        grid = []
        for dwell in DWELLS_S:
            for beta in BETAS:
                g = gate_metrics(apply(val, em, beta, dwell, mode), "tracker")
                grid.append(dict(dwell=dwell, beta=beta, val_balanced=g["balanced"], val_switch_f1=g["switch_f1"]))
        best = max(grid, key=lambda x: x["val_balanced"])
        res["grid"][mode] = dict(best=best, all=grid)
        t = brief(gate_metrics(apply(test, em, best["beta"], best["dwell"], mode), "tracker"))
        rnd = [gate_metrics(random_switcher(test, t["n_pred"], s), "tracker") for s in range(N_RANDOM)]
        t["random_switch_f1"] = float(np.mean([g["switch_f1"] for g in rnd]))
        t["random_balanced"] = float(np.mean([g["balanced"] for g in rnd]))
        res["test"]["hmm_" + mode] = t

    (OUT / name).mkdir(parents=True, exist_ok=True)
    with open(OUT / name / "summary.json", "w") as f:
        json.dump(res, f, indent=1)

    print(f"\n== {name} ({path.name})  emission mu0 {em['mu0']:+.4f} mu1 {em['mu1']:+.4f} sd {em['sd']:.4f}")
    for mode in ("filter", "smoother"):
        b = res["grid"][mode]["best"]
        print(f"  {mode:8s} picked on val: dwell {b['dwell']} s, beta {b['beta']}  (val balanced {100 * b['val_balanced']:.1f})")
    print(f"  {'test':14s} {'balanced':>8s} {'right':>6s} {'Sw-F1':>6s} {'random Sw-F1':>12s} {'latency':>8s} {'switches':>9s}")
    for k, t in res["test"].items():
        rf = f"{100 * t['random_switch_f1']:12.1f}" if "random_switch_f1" in t else f"{'':12s}"
        print(f"  {k:14s} {100 * t['balanced']:8.1f} {100 * t['right']:6.1f} {100 * t['switch_f1']:6.1f} {rf} "
              f"{t['latency_s']:7.2f}s {t['n_pred']:5d}/{t['n_true']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["gru_mel"])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in args.runs:
        run(name, device)
    print(f"\n-> {OUT}/<run>/summary.json")


if __name__ == "__main__":
    main()
