"""Waveform metrics at 16 kHz against the dynamically attended talker, switch analysis and clustered statistics.

Definitions
  SI-SDR     scale-invariant SDR (Le Roux et al. 2019), no mean removal
  SI-SNR     SI-SDR after removing the mean of both signals
  SDR        10 log10 |s|^2 / |s - s_hat|^2 (plain signal-to-distortion ratio, no scale or filter allowance;
             not BSS-eval SDR)
  ...i       metric(output, target) - metric(mixture, target) on the same samples
  selection  on 2 s windows of stable attention with both talkers active (RMS > -40 dB re. trial RMS):
             correct when SI-SDR(output, attended) > SI-SDR(output, unattended)
Switch detection from the waveform: every 0.25 s, the talker whose 2 s SI-SDR against the output is higher
(causal window ending at that time) is the decoded talker; a 1 s median filter removes flicker; a decoded switch is
a change of the decoded talker. A true switch is detected when a decoded switch to the newly attended talker
follows it within 5 s (SGAD's definition); latency = time to that first matching decoded switch. Each decoded
switch matches at most one true switch; unmatched decoded switches are false alarms, unmatched true switches misses.
"""
import numpy as np
import torch

SR = 16000


def si_sdr(est, ref, eps=1e-8):
    a = (est * ref).sum(-1, keepdims=True) / ((ref * ref).sum(-1, keepdims=True) + eps)
    t = a * ref
    return 10 * np.log10(((t * t).sum(-1) + eps) / (((est - t) ** 2).sum(-1) + eps))


def si_sdr_torch(est, ref, eps=1e-8):
    a = (est * ref).sum(-1, keepdim=True) / ((ref * ref).sum(-1, keepdim=True) + eps)
    t = a * ref
    return 10 * torch.log10(((t * t).sum(-1) + eps) / (((est - t) ** 2).sum(-1) + eps))


def si_snr(est, ref):
    return si_sdr(est - est.mean(-1, keepdims=True), ref - ref.mean(-1, keepdims=True))


def sdr(est, ref, eps=1e-8):
    return 10 * np.log10(((ref * ref).sum(-1) + eps) / (((ref - est) ** 2).sum(-1) + eps))


def intrusive(est, ref, mix):
    out = {}
    for name, f in (("si_sdr", si_sdr), ("si_snr", si_snr), ("sdr", sdr)):
        v, m = float(f(est, ref)), float(f(mix, ref))
        out[name], out[name + "_mix"], out[name + "i"] = v, m, v - m
    return out


def quality(est, ref):
    from pesq import pesq
    from pystoi import stoi
    out = {}
    try:
        out["pesq_wb"] = float(pesq(SR, ref, est, "wb"))
    except Exception:
        out["pesq_wb"] = float("nan")
    out["stoi"] = float(stoi(ref, est, SR, extended=False))
    out["estoi"] = float(stoi(ref, est, SR, extended=True))
    return out


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def selection(est, att, unatt, lab16, win_s=2.0, rel_db=-40.0):
    """Per 2 s stable window with both talkers active: 1 if closer (SI-SDR) to the attended talker."""
    n = int(win_s * SR)
    ref_db = rms_db(att + unatt)
    res = []
    for s in range(0, len(est) - n + 1, n):
        sl = slice(s, s + n)
        if (lab16[sl] != lab16[s]).any():
            continue
        if rms_db(att[sl]) - ref_db < rel_db or rms_db(unatt[sl]) - ref_db < rel_db:
            continue
        res.append(dict(start=s / SR, correct=int(si_sdr(est[sl], att[sl]) > si_sdr(est[sl], unatt[sl])),
                        side=int(lab16[s])))
    return res


def decoded_talker(est, left, right, hop_s=0.25, win_s=2.0, med_s=1.0):
    """Talker (0 left, 1 right) whose causal 2 s SI-SDR against the output is higher, every hop_s."""
    hop, win = int(hop_s * SR), int(win_s * SR)
    ends = np.arange(win, len(est) + 1, hop)
    d = np.array([int(si_sdr(est[e - win:e], right[e - win:e]) > si_sdr(est[e - win:e], left[e - win:e]))
                  for e in ends])
    k = max(1, int(med_s / hop_s)) | 1
    pad = np.pad(d, (k // 2, k // 2), mode="edge")
    d = np.array([int(np.median(pad[i:i + k])) for i in range(len(d))])
    return ends / SR, d


def switches_of(times, states):
    idx = np.flatnonzero(np.diff(states) != 0) + 1
    return [(times[i], int(states[i])) for i in idx]


def match_switches(true_sw, pred_sw, tol_s=5.0):
    """true_sw / pred_sw: [(time, new_side)]. Greedy in time order."""
    used, lat, hits = set(), [], 0
    for t, side in true_sw:
        cand = [i for i, (p, s) in enumerate(pred_sw) if i not in used and s == side and t <= p <= t + tol_s]
        if cand:
            used.add(cand[0])
            hits += 1
            lat.append(pred_sw[cand[0]][0] - t)
    fp, fn = len(pred_sw) - len(used), len(true_sw) - hits
    return dict(tp=hits, fp=fp, fn=fn, latencies=lat)


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def cluster_bootstrap(df, col, cluster="subject", n=2000, seed=0):
    """Mean of per-cluster means with a 95 % CI from resampling clusters (subjects)."""
    g = df.groupby(cluster)[col].mean().dropna().values
    if len(g) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n_clusters=0)
    rng = np.random.default_rng(seed)
    boots = rng.choice(g, size=(n, len(g)), replace=True).mean(1)
    return dict(mean=float(g.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                n_clusters=int(len(g)))


def describe(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=float("nan"), median=float("nan"), std=float("nan"), n=0)
    return dict(mean=float(x.mean()), median=float(np.median(x)), std=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                n=int(len(x)))
