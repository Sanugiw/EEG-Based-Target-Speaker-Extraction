"""Stay/switch semi-Markov filter (switch_tse's, vendored) with SAGE's switch signal, memory tracking and the metrics.

Filter: the (talker, dwell age) posterior is a left/right HSMM read relative to the memory. The switch hazard is
    P(switch | age a) = sigmoid(h0[a] + sum_k w_k z_k(t) exp(-kappa_k u(t)) + b)
z_k = z-scored hazard feature k (NODE_V2's EEG hazard h(t) and/or SAGE's logit p_sw), u = MC-dropout uncertainty
(SAGE Eq. 6, 'uncertainty-driven conservative strategy': a switch signal is trusted less where u is large).
Matching evidence: NODE_V2's 2 s margin (the only 'which talker' evidence; unchanged from switch_tse).
Metrics are switch_tse's (switch.py: memory accuracy, Sw-F1 within 5 s and polarity-matched, false switches per trial,
delay, NLL, oracle SI-SDRi) plus polarity-free ones, because a hazard cannot say which talker is attended.
"""
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.dont_write_bytecode = True
import config as C
import data as D


# ================================================================ filter
def dwell_steps(listens):
    return np.asarray([(b - a) / C.EEG_FS / C.DEC_HOP_S for l in listens for a, b, _ in l["segments"][:-1]], float)


def gamma_hazard_logits(listens):
    r = dwell_steps(listens)
    k, theta = r.mean() ** 2 / r.var(), r.var() / r.mean()
    A = int(math.ceil(C.MAX_AGE_S / C.DEC_HOP_S))
    surv = stats.gamma.sf(np.arange(A + 1), k, scale=theta)
    h = np.clip(1.0 - surv[1:] / np.maximum(surv[:-1], 1e-12), 1e-6, 1 - 1e-6)
    return np.log(h / (1 - h)).astype(np.float32), dict(gamma_shape=k, gamma_scale_s=theta * C.DEC_HOP_S,
                                                        mean_dwell_s=r.mean() * C.DEC_HOP_S)


class StaySwitchFilter(nn.Module):
    def __init__(self, h0_logits, haz_mu, haz_sd, beta0, n_haz, use_unc=False):
        super().__init__()
        self.register_buffer("h0_init", torch.as_tensor(h0_logits))
        self.h0 = nn.Parameter(torch.as_tensor(h0_logits).clone())
        self.w_h = nn.Parameter(torch.zeros(n_haz), requires_grad=n_haz > 0)
        self.b_h = nn.Parameter(torch.zeros(()), requires_grad=n_haz > 0)
        self.kappa = nn.Parameter(torch.zeros(n_haz), requires_grad=use_unc and n_haz > 0)   # trust = exp(-softplus(kappa) u)
        self.log_beta = nn.Parameter(torch.log(torch.as_tensor(beta0, dtype=torch.float32)))
        self.register_buffer("haz_mu", torch.as_tensor(haz_mu, dtype=torch.float32))
        self.register_buffer("haz_sd", torch.as_tensor(haz_sd, dtype=torch.float32))
        self.use_unc = use_unc

    def hazard(self, haz, unc):                                   # (B, T, K), (B, T, K) -> (B, T, A)
        z = (haz - self.haz_mu) / self.haz_sd
        if self.use_unc:
            z = z * torch.exp(-F.softplus(self.kappa) * unc)
        return torch.sigmoid(self.h0[None, None] + ((z * self.w_h).sum(-1) + self.b_h)[..., None])

    def forward(self, ev, haz, unc):
        B, T, _ = ev.shape
        h = self.hazard(haz, unc)
        llr = (ev * self.log_beta.exp()).sum(-1).clamp(-30, 30)
        p = ev.new_zeros(B, 2, self.h0.numel())
        p[:, :, 0] = 0.5
        out = []
        for t in range(T):
            if t:
                ht = h[:, t][:, None]
                stay, leave = p * (1 - ht), p * ht
                new = torch.zeros_like(p)
                new[..., 1:] = stay[..., :-1]
                new[..., -1] = new[..., -1] + stay[..., -1]
                new[..., 0] = leave.sum(-1).flip(1)
                p = new
            em = torch.stack([torch.sigmoid(llr[:, t]), torch.sigmoid(-llr[:, t])], 1)[..., None]
            p = p * em
            p = p / p.sum((1, 2), keepdim=True).clamp_min(1e-30)
            out.append(p[:, 0].sum(-1))
        return torch.stack(out, 1)

    def regulariser(self):
        d = self.h0 - self.h0_init
        return C.H0_REG * (d ** 2).mean() + C.SMOOTH_REG * ((self.h0[1:] - self.h0[:-1]) ** 2).mean()


def bce(p_left, target, valid):
    p = p_left.clamp(1e-5, 1 - 1e-5)
    return (-(target * p.log() + (1 - target) * (1 - p).log()) * valid).sum() / valid.sum()


def stack(listens, keys):
    return {k: torch.from_numpy(np.stack([l[k] for l in listens]).astype(np.float32)) for k in keys}


def _ev(listens, ev_keys):
    return torch.stack([stack(listens, [k])[k] for k in ev_keys], -1)


def feats(listens, haz_keys, unc_key, device, ev_keys=("node_margin",)):
    m = _ev(listens, ev_keys).to(device)
    haz = torch.stack([stack(listens, [k])[k] for k in haz_keys], -1).to(device) if haz_keys else m.new_zeros(*m.shape[:2], 0)
    unc = (stack(listens, [unc_key])[unc_key].to(device)[..., None].expand_as(haz).contiguous() if unc_key
           else torch.zeros_like(haz))
    return m, haz, unc


def fit_filter(train, val, haz_keys, unc_key, device, ev_keys=("node_margin",)):
    """haz_keys: hazard features (e.g. ['node_haz', 'sage_logit']); unc_key: 'sage_unc' or None; ev_keys: matching evidence
    (left - right margins). Everything is fitted on the validation listens (switch_tse's protocol)."""
    h0, dwell = gamma_hazard_logits(train)
    m, haz, unc = feats(val, haz_keys, unc_key, device, ev_keys)
    b = {k: v.to(device) for k, v in stack(val, ["target", "valid"]).items()}
    tg, vd = b["target"], b["valid"]
    mu = haz.mean((0, 1)) if haz_keys else haz.new_zeros(0)
    sd = haz.std((0, 1)).clamp_min(1e-6) if haz_keys else haz.new_ones(0)
    left, right = (tg > 0.5) & (vd > 0), (tg < 0.5) & (vd > 0)
    beta0 = []
    for k in range(m.shape[-1]):
        mu0, mu1 = m[..., k][left].mean(), m[..., k][right].mean()
        sd2 = 0.5 * (m[..., k][left].var() + m[..., k][right].var())
        beta0.append(float(max((mu0 - mu1) / sd2, 1e-2)) / m.shape[-1])
    filt = StaySwitchFilter(h0, mu, sd, beta0, len(haz_keys), use_unc=unc_key is not None).to(device)
    opt = torch.optim.Adam([p for p in filt.parameters() if p.requires_grad], lr=C.FIT_LR)
    for step in range(C.FIT_STEPS):
        loss = bce(filt(m, haz, unc), tg, vd) + filt.regulariser()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return filt.eval(), dwell, float(loss)


@torch.no_grad()
def posterior(filt, listens, haz_keys, unc_key, device, ev_keys=("node_margin",)):
    return filt(*feats(listens, haz_keys, unc_key, device, ev_keys)).cpu().numpy()


# ================================================================ memory + guidance
def memory_track(p_left, times, theta, refractory_s, start=None):
    """P(left) (T,) -> memory talker (0 = left, 1 = right) and P(other than memory). start: force the first memory."""
    mem = int(p_left[0] < 0.5) if start is None else start
    last, out_mem, out_other = -1e9, [], []
    for t, pl in zip(times, p_left):
        p_other = pl if mem == 1 else 1 - pl
        if p_other > theta and t - last >= refractory_s:
            mem, last, p_other = 1 - mem, t, 1 - p_other
        out_mem.append(mem)
        out_other.append(p_other)
    return np.array(out_mem), np.array(out_other)


def detect_events(score, times, thr, refractory_s):
    """Causal event detector on a switch score (T,): fire on an upward crossing of thr if the last event is >= refractory ago."""
    ev, last = [], -1e9
    for k in range(1, len(score)):
        if score[k] >= thr > score[k - 1] and times[k] - last >= refractory_s:
            ev.append(times[k]); last = times[k]
    return np.array(ev)


def switch_tracker(events, times, start):
    """Memory that starts at `start` and flips at every detected event (known start: isolates the switch detector)."""
    mem = np.empty(len(times), int)
    cur, e = start, 0
    for k, t in enumerate(times):
        while e < len(events) and events[e] <= t:
            cur, e = 1 - cur, e + 1
        mem[k] = cur
    return mem


# ================================================================ metrics (switch_tse's, plus polarity-free)
def _switches(side, valid, times):
    return [(times[n], side[n]) for n in range(1, len(side)) if valid[n] and valid[n - 1] and side[n] != side[n - 1]]


def event_match(true_t, det_t, tol=C.SWITCH_TOL_S):
    """one-to-one match of detected events to true ones in [t, t + tol]; returns (matched, delays)."""
    used, lat = set(), []
    for tg in true_t:
        for k, tp in enumerate(det_t):
            if k not in used and tg <= tp <= tg + tol:
                used.add(k); lat.append(tp - tg)
                break
    return len(used), lat


def decision_metrics(listens, mems, p_lefts=None):
    corr, sides, n_match, n_pred, n_gt, lat, nll = [], [], 0, 0, 0, [], []
    pf_match, flip_acc = 0, []
    for l, mem, pl in zip(listens, mems, p_lefts if p_lefts is not None else [None] * len(listens)):
        v, true = l["valid"], (l["target"] < 0.5).astype(int)
        corr.append((mem == true)[v]); sides.append(true[v])
        a = float((mem == true)[v].mean())
        flip_acc.append(max(a, 1 - a))                                     # segmentation quality up to a global polarity flip
        gt, pr = _switches(true, v, l["times"]), _switches(mem, np.ones_like(v), l["times"])
        used = set()
        for tg, sg in gt:
            for k, (tp, spd) in enumerate(pr):
                if k not in used and tg <= tp <= tg + C.SWITCH_TOL_S and spd == sg:
                    used.add(k); lat.append(tp - tg)
                    break
        mt, _ = event_match([t for t, _ in gt], [t for t, _ in pr])
        pf_match += mt
        n_match, n_pred, n_gt = n_match + len(used), n_pred + len(pr), n_gt + len(gt)
        if pl is not None:
            p = np.clip(pl, 1e-5, 1 - 1e-5)
            y = l["target"]
            nll.append((-(y * np.log(p) + (1 - y) * np.log(1 - p)))[v])
    corr, sides = np.concatenate(corr), np.concatenate(sides)
    per = {s: float(corr[sides == s].mean()) for s in (0, 1)}
    out = dict(acc=float(np.mean([per[0], per[1]])), acc_left=per[0], acc_right=per[1],
               acc_up_to_flip=float(np.mean(flip_acc)),
               sw_f1=2 * n_match / max(n_pred + n_gt, 1), sw_f1_polarity_free=2 * pf_match / max(n_pred + n_gt, 1),
               switches_per_trial=n_pred / len(listens), false_per_trial=(n_pred - n_match) / len(listens),
               true_per_trial=n_gt / len(listens), delay_s=float(np.mean(lat)) if lat else float("nan"))
    if nll:
        out["nll"] = float(np.concatenate(nll).mean())
    return out


def _si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-8) * ref
    return 10 * np.log10((proj @ proj + 1e-8) / ((est - proj) @ (est - proj) + 1e-8))


def segments_of(l):
    x = D.audio8k(l["mix_file"])
    n = min(x.shape[1], int(C.TRIAL_SAMPLES / C.EEG_FS * C.METRIC_SR))
    t = np.arange(n) / C.METRIC_SR
    lab = l["labels"][np.minimum((t * C.EEG_FS).astype(int), C.TRIAL_SAMPLES - 1)]
    lab = np.where(t >= l["times"][0], lab, -1)
    bounds = np.flatnonzero(np.diff(np.concatenate([[-2], lab, [-2]])) != 0)
    return [(a, b, int(lab[a])) for a, b in zip(bounds[:-1], bounds[1:]) if lab[a] >= 0 and b - a >= C.MIN_SEG_S * C.METRIC_SR]


_SEG = {}


def _seg_cache(l):
    key = (l["subject"], l["trial"])
    if key not in _SEG:
        x = D.audio8k(l["mix_file"])
        rows = []
        for a, b, side in segments_of(l):
            t = np.arange(a, b) / C.METRIC_SR
            k = np.clip(np.searchsorted(l["times"], t, side="right") - 1, 0, len(l["times"]) - 1)
            ref, xm = x[side, a:b], x[0, a:b] + x[1, a:b]
            rows.append((k, ref, xm, x[0, a:b], x[1, a:b], _si_sdr(xm, ref)))
        _SEG[key] = rows
    return _SEG[key]


def oracle_sisdr(listens, mems, ws):
    """Output (1 - w) mixture + w memory talker (clean streams), SI-SDRi per true attention segment at 8 kHz."""
    out, mix = [], []
    for l, mem, w in zip(listens, mems, ws):
        for k, ref, xm, x0, x1, ms in _seg_cache(l):
            m, g = mem[k], w[k]
            out.append(_si_sdr((1 - g) * xm + g * np.where(m == 0, x0, x1), ref)); mix.append(ms)
    cap = C.SI_SDR_CAP
    v, mx = np.clip(out, -cap, cap), np.clip(mix, -cap, cap)
    return dict(si_sdr=float(v.mean()), si_sdri=float((v - mx).mean()), si_sdr_mixture=float(mx.mean()), n_segments=len(v))
