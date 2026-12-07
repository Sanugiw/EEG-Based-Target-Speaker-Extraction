"""
AASD metrics (paper Sec. 3.3), aggregated over all test streams.

  Acc    : window-level accuracy.
  Sw-F1  : event-level switch F1 = 2 N_match / (N_pred + N_gt). A ground-truth switch (window whose dominant
           label differs from the previous window's) is matched by the FIRST predicted switch within
           [t_gt, t_gt + tol] (tol = 5.0 s); each predicted switch can be matched once (not specified in the paper).
  SDL    : mean delay (s) between matched predicted and ground-truth switches.
  FS/trial : false switches per trial = predicted switches matched to no ground-truth switch, per stream. For
           extraction every false switch is an audible jump to the other talker, which accuracy hides.
  ECE    : (probabilistic decision layers) expected calibration error of P(predicted side), 10 equal-width bins
           of confidence; NLL = mean negative log-likelihood of the true side.
"""

import numpy as np


def switch_events(y, times):
    idx = np.nonzero(y[1:] != y[:-1])[0] + 1
    return times[idx], y[idx]


def match_switches(y_true, y_pred, times, tol):
    gt_t, gt_y = switch_events(y_true, times)
    pr_t, pr_y = switch_events(y_pred, times)
    used = np.zeros(len(pr_t), bool)
    delays = []
    for t, lab in zip(gt_t, gt_y):
        cand = np.nonzero(~used & (pr_t >= t) & (pr_t <= t + tol))[0]
        if len(cand):
            used[cand[0]] = True
            delays.append(pr_t[cand[0]] - t)
    return len(delays), len(pr_t), len(gt_t), delays


def evaluate(streams_pred, tol):
    """streams_pred: list of (y_true, y_pred, times[, subj]) per stream -> dict of metrics."""
    correct = total = n_match = n_pred = n_gt = 0
    n_streams = len(streams_pred)
    delays, per_subj = [], {}
    for item in streams_pred:
        yt, yp, tm = item[:3]
        c = int((yt == yp).sum())
        correct += c
        total += len(yt)
        m, p, g, d = match_switches(yt, yp, tm, tol)
        n_match, n_pred, n_gt = n_match + m, n_pred + p, n_gt + g
        delays += d
        if len(item) > 3:
            a = per_subj.setdefault(item[3], [0, 0])
            a[0] += c
            a[1] += len(yt)
    return {"acc": correct / max(total, 1),
            "sw_f1": 2 * n_match / max(n_pred + n_gt, 1),
            "sdl": float(np.mean(delays)) if delays else float("nan"),
            "fs_per_trial": (n_pred - n_match) / max(n_streams, 1), "sw_per_trial": n_pred / max(n_streams, 1),
            "n_match": n_match, "n_pred": n_pred, "n_gt": n_gt, "n_windows": total, "n_streams": n_streams,
            "per_subject_acc": {k: v[0] / v[1] for k, v in sorted(per_subj.items())}}


def calibration(ys, probs, n_bins=10):
    """ys, probs: lists of per-stream arrays (true side 0/1, P(right)) -> dict(ece, nll)."""
    y = np.concatenate(ys).astype(float)
    p = np.clip(np.concatenate(probs).astype(float), 1e-6, 1 - 1e-6)
    conf = np.maximum(p, 1 - p)
    hit = ((p > 0.5) == (y > 0.5)).astype(float)
    b = np.minimum(((conf - 0.5) * 2 * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(hit[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(n_bins) if (b == k).any())
    return {"ece": float(ece), "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}
