"""Can attention switches be anticipated? Two parts, both on frozen Encoder_NODE checkpoints (no encoder training):

    python switch_forecast.py analyze                 # time-locked p_switch / matching margin around key presses
    python switch_forecast.py forecast                # train + test small forecast heads (switch within 0.5/1/2 s)
    python switch_forecast.py all --runs gru_mel cde_mel

ANALYZE  For every test key press (179/184 label change) with no other press in the 4 s before it, the tracker's
         p_switch and the matching margin are cut from -5 s to +5 s and averaged (bootstrap 95% CI over presses).
         The margin is signed towards the talker attended BEFORE the press (> 0 = still tracking the old talker).
         Baseline = decision steps more than 3 s from any press. Onset = earliest time from which the curve stays
         outside the baseline band up to the press (p_switch above it, margin below it).
FORECAST Causal heads predict "a key press within the next 0.5 / 1 / 2 s" every 0.25 s from features that use
         only the past. Three inputs, to separate attention from motor preparation:
           margin  matching margin history only (speech tracking: cannot see finger movement)
           state   the encoder's slow state only (EEG-only: could pick up motor preparation)
           full    both
         Trained on train listens, early-stopped on val, scored on test with AUROC / AUPRC per horizon.
Outputs: results/Encoder_NODE/switch_forecast/<run>/{analysis.json, analysis.png, forecast.json, forecast.png}
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from data import Store
from model import System

OUT = C.OUT_DIR / "switch_forecast"
STEP = C.DEC_HOP_S                                   # 0.25 s decision grid
HORIZONS = (0.5, 1.0, 2.0)
MIN_GAP_S = 4.0                                       # analysis: no other press in the 4 s before a press
BASE_GAP_S = 3.0                                      # baseline: decision steps > 3 s from any press


# ================================================================ features from a frozen checkpoint
@torch.no_grad()
def extract(run, store, splits, device):
    ck = torch.load(C.CKPT_DIR / run / "stage3_best.pt", map_location="cpu", weights_only=False)
    system = System(len(store.subjects), store.n_feat, ck["core"]).to(device).eval()
    system.load_state_dict(ck["model"])
    out = {}
    for split in splits:
        listens, rows = store.split(split), []
        for i in range(0, len(listens), C.EVAL_BATCH):
            chunk = listens[i:i + C.EVAL_BATCH]
            b = store.full_batch(chunk)
            eeg, sp, subj = (torch.from_numpy(b[k]).to(device) for k in ("eeg", "sp", "subj"))
            o = system.enc(eeg, subj)
            _, margin, idx, tr = system.decisions(o["e"], system.speech(sp), o["slow"])
            slow = o["slow"][:, idx]
            times = C.INIT_S + (idx.cpu().numpy() + 1) / C.MODEL_FS
            for j, l in enumerate(chunk):
                lab = l["labels"]                                         # 128 Hz, -1 unknown
                ch = np.flatnonzero((lab[1:] != lab[:-1]) & (lab[1:] >= 0) & (lab[:-1] >= 0)) + 1
                presses = [(k / C.EEG_FS, int(lab[k - 1])) for k in ch]   # (time s, side attended before)
                side = lab[np.minimum((times * C.EEG_FS).astype(int), C.TRIAL_SAMPLES - 1)]
                rows.append(dict(subject=l["subject"], times=times, margin=margin[j].cpu().numpy(),
                                 p_sw=tr["p_sw"][j].cpu().numpy(), slow=slow[j].cpu().numpy(),
                                 side=side, presses=presses))
        out[split] = rows
    return out


# ================================================================ part 1: time-locked analysis
def time_locked(rows, key, signed):
    rel = np.round(np.arange(-5, 5 + 1e-9, STEP), 2)
    curves, base = [], []
    for r in rows:
        pt = np.array([p for p, _ in r["presses"]])
        for k, (tp, old) in enumerate(r["presses"]):
            if k > 0 and tp - r["presses"][k - 1][0] < MIN_GAP_S:
                continue
            v = r[key] * (1 if old == 0 else -1) if signed else r[key]
            c = np.interp(tp + rel, r["times"], v, left=np.nan, right=np.nan)
            curves.append(c)
        far = np.all(np.abs(r["times"][:, None] - pt[None]) > BASE_GAP_S, axis=1) if len(pt) else np.ones(len(r["times"]), bool)
        side = r["side"]
        v = r[key] if not signed else np.where(side == 0, r[key], -r[key])   # baseline: signed to current talker
        base.append(v[far & (side >= 0)])
    return rel, np.array(curves), np.concatenate(base)


def boot_ci(curves, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(curves), (n, len(curves)))
    means = np.stack([np.nanmean(curves[i], 0) for i in idx])
    return np.nanmean(curves, 0), np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0)


def onset(rel, lo, hi, b_lo, b_hi, above):
    """Earliest t <= 0 from which the curve's CI stays outside the baseline band up to t = 0."""
    out = (lo > b_hi) if above else (hi < b_lo)
    t0 = None
    for t, o in zip(rel[::-1], out[::-1]):
        if t > 0:
            continue
        if not o:
            break
        t0 = t
    return None if t0 is None else float(t0)


def analyze(run, feats):
    rows = feats["test"]
    res, fig, axes = {}, *plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (key, signed, above, name) in zip(axes, [("p_sw", False, True, "p_switch"),
                                                     ("margin", True, False, "margin (old - new talker)")]):
        rel, curves, base = time_locked(rows, key, signed)
        m, lo, hi = boot_ci(curves)
        rng = np.random.default_rng(1)
        bm = np.array([rng.choice(base, len(base)).mean() for _ in range(1000)])
        b_lo, b_hi = np.percentile(bm, [2.5, 97.5])
        # local pre-press baseline (-4.5 to -2.5 s): the wide training labels lift p_switch near every switch,
        # so "different from far-away moments" is not the same as "rising towards this press"
        win = (rel >= -4.5) & (rel <= -2.5)
        loc = np.nanmean(curves[:, win], 1)
        lm = np.array([np.nanmean(rng.choice(loc, len(loc))) for _ in range(1000)])
        l_lo, l_hi = np.percentile(lm, [2.5, 97.5])
        t_on = onset(rel, lo, hi, l_lo, l_hi, above)
        res[key] = dict(n_presses=int(len(curves)), baseline_far=float(base.mean()), baseline_far_ci=[float(b_lo), float(b_hi)],
                        baseline_local=float(np.nanmean(loc)), baseline_local_ci=[float(l_lo), float(l_hi)],
                        onset_s=t_on, mean_at=dict(zip([f"{t:+.2f}" for t in rel], map(float, m))))
        ax.fill_between(rel, lo, hi, alpha=0.25)
        ax.plot(rel, m, lw=1.6)
        ax.axhspan(b_lo, b_hi, color="0.6", alpha=0.3, label="far from presses")
        ax.axhspan(l_lo, l_hi, color="tab:orange", alpha=0.2, label="pre-press (-4.5 to -2.5 s)")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        if t_on is not None:
            ax.axvline(t_on, color="tab:red", lw=0.8, ls=":", label=f"onset {t_on:+.2f} s")
        ax.set(title=f"{run}: {name}", xlabel="time from key press (s)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / "analysis.png", dpi=130)
    plt.close(fig)
    (d / "analysis.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"  {run} {k:7s} presses={v['n_presses']}  pre-press baseline={v['baseline_local']:.4f}  onset={v['onset_s']}")
    return res


# ================================================================ part 2: forecast heads
def sequences(rows, inputs):
    """Per listen: causal features (N, F) and targets (N, len(HORIZONS)); targets = press within (t, t + h]."""
    X, Y = [], []
    for r in rows:
        m = r["margin"]
        dm = np.concatenate([[0], np.diff(m)])
        parts = []
        if inputs in ("margin", "full"):
            parts += [m[:, None], np.abs(m)[:, None], dm[:, None]]
        if inputs in ("state", "full"):
            parts.append(r["slow"])
        X.append(np.concatenate(parts, 1).astype(np.float32))
        pt = np.array([p for p, _ in r["presses"]])
        y = [np.any((pt[None] > r["times"][:, None]) & (pt[None] <= r["times"][:, None] + h), 1) if len(pt)
             else np.zeros(len(r["times"]), bool) for h in HORIZONS]
        Y.append(np.stack(y, 1).astype(np.float32))
    return X, Y


class ForecastHead(nn.Module):
    """Causal GRU over the decision-step features -> one logit per horizon."""

    def __init__(self, n_in, hid=32):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, hid), nn.GELU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.out = nn.Linear(hid, len(HORIZONS))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.out(h)


def scores(head, X, Y, device):
    head.eval()
    with torch.no_grad():
        p = [torch.sigmoid(head(torch.from_numpy(x)[None].to(device)))[0].cpu().numpy() for x in X]
    p, y = np.concatenate(p), np.concatenate(Y)
    return {f"{h}s": dict(auroc=float(roc_auc_score(y[:, k], p[:, k])), auprc=float(average_precision_score(y[:, k], p[:, k])),
                          pos_rate=float(y[:, k].mean())) for k, h in enumerate(HORIZONS)}, p, y


def train_head(feats, inputs, device, epochs=60, patience=10, seed=0):
    torch.manual_seed(seed)
    Xtr, Ytr = sequences(feats["train"], inputs)
    Xva, Yva = sequences(feats["val"], inputs)
    Xte, Yte = sequences(feats["test"], inputs)
    head = ForecastHead(Xtr[0].shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    pos = np.concatenate(Ytr).mean(0)
    pw = torch.tensor((1 - pos) / pos, device=device)
    pad = lambda arrs: nn.utils.rnn.pad_sequence([torch.from_numpy(a) for a in arrs], batch_first=True)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        head.train()
        order = np.random.default_rng(seed + ep).permutation(len(Xtr))
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            x, y = pad([Xtr[k] for k in b]).to(device), pad([Ytr[k] for k in b]).to(device)
            mask = pad([np.ones(len(Xtr[k]), np.float32) for k in b]).to(device)
            loss = (F.binary_cross_entropy_with_logits(head(x), y, pos_weight=pw, reduction="none").mean(-1) * mask).sum() / mask.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        va = np.mean([v["auroc"] for v in scores(head, Xva, Yva, device)[0].values()])
        if va > best:
            best, best_state, bad = va, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    test, p, y = scores(head, Xte, Yte, device)
    return dict(val_mean_auroc=float(best), epochs=ep + 1, test=test), p


def forecast(run, feats, device):
    res = {}
    for inputs in ("margin", "state", "full"):
        r, _ = train_head(feats, inputs, device)
        res[inputs] = r
        print(f"  {run} forecast[{inputs:6s}] " + "  ".join(
            f"{h}: AUROC {v['auroc']:.3f} AUPRC {v['auprc']:.3f} (pos {v['pos_rate']:.3f})" for h, v in r["test"].items()))
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "forecast.json").write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    w = 0.25
    for k, inputs in enumerate(("margin", "state", "full")):
        ax.bar(np.arange(len(HORIZONS)) + (k - 1) * w, [res[inputs]["test"][f"{h}s"]["auroc"] for h in HORIZONS], w, label=inputs)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set(xticks=range(len(HORIZONS)), xticklabels=[f"within {h} s" for h in HORIZONS], ylabel="test AUROC",
           ylim=(0.4, max(0.75, ax.get_ylim()[1])), title=f"{run}: switch forecast")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "forecast.png", dpi=130)
    plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["analyze", "forecast", "all"])
    ap.add_argument("--runs", nargs="+", default=["gru_mel", "cde_mel"])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = Store()
    for run in args.runs:
        splits = ["test"] if args.what == "analyze" else ["train", "val", "test"]
        feats = extract(run, store, splits, device)
        if args.what in ("analyze", "all"):
            analyze(run, feats)
        if args.what in ("forecast", "all"):
            forecast(run, feats, device)


if __name__ == "__main__":
    main()
