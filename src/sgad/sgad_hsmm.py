"""
HSMM decision layer: replaces the SGAD layer on the same frozen evidence delta_t (no training).

Two hidden sides (0 = left, 1 = right). The time since the current attention segment started (its age) is part of
the state, so the chance of a switch depends on how long attention has already stayed (an explicit-duration HMM):

  dwell     segment durations of the TRAINING streams' labels (completed segments only; the last segment of a
            stream is cut off by the trial end) -> gamma fit by moments (shape ~4, scale ~2.5 s on AASD), on the
            window grid -> hazard h[a] = P(switch after this step | segment has lasted a + 1 steps).
            Ages >= MAX_AGE_SEC share the last hazard.
  evidence  delta_t | side ~ N(mu_side, sd), fitted on the VALIDATION margins (training margins are in-sample and
            far too reliable); log-likelihood ratio llr_t scaled by tau, because overlapping 1 s windows on a 0.2 s
            grid are not independent. tau is the only tuned parameter, chosen on validation.
  output    P(right)_t from the causal forward filter (lag 0) or a fixed-lag smoother (decision at t uses evidence up
            to t + lag steps, i.e. lag * step seconds of latency); the hard decision is P(right) > 0.5.
            A stream starts at its first attention marker, so the filter starts at age 0 with P(right) = 0.5.

kind="hmm" is the same filter with a constant hazard 1 / mean dwell (geometric durations, no age), for comparison.
"""

import numpy as np
from scipy import stats

MAX_AGE_SEC = 40.0
TAU_GRID = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2)


def dwell_runs(streams):
    """Completed attention segments of the streams' window labels, in window steps."""
    runs = []
    for s in streams:
        y = s["labels"]
        b = np.r_[0, np.nonzero(y[1:] != y[:-1])[0] + 1, len(y)]
        runs += list(np.diff(b)[:-1])
    return np.asarray(runs, float)


def hazard(streams, step_sec, kind="hsmm"):
    """-> per-age switch hazard (length 1 for the HMM) and the fitted dwell description."""
    r = dwell_runs(streams) * step_sec
    if kind == "hmm":
        return np.array([step_sec / r.mean()]), {"mean_s": r.mean()}
    k, theta = r.mean() ** 2 / r.var(), r.var() / r.mean()
    edges = np.arange(int(np.ceil(MAX_AGE_SEC / step_sec)) + 1) * step_sec
    surv = stats.gamma.sf(edges, k, scale=theta)                 # P(D > a steps)
    h = 1.0 - surv[1:] / np.maximum(surv[:-1], 1e-12)            # P(D = a + 1 | D > a)
    return np.clip(h, 1e-6, 1 - 1e-6), {"gamma_shape": k, "gamma_scale_s": theta, "mean_s": r.mean()}


def fit_evidence(items):
    """Gaussian delta | side, pooled sd, from labelled (validation) streams."""
    d = np.concatenate([np.asarray(it["delta"], float) for it in items])
    y = np.concatenate([it["y"] for it in items])
    return d[y == 0].mean(), d[y == 1].mean(), np.sqrt(0.5 * (d[y == 0].var() + d[y == 1].var()))


def _transition(p, h):
    """One step of the side x age chain: p (B, 2, A) -> (B, 2, A)."""
    stay, leave = p * (1 - h), p * h
    new = np.zeros_like(p)
    new[..., 1:] = stay[..., :-1]                                # one step older
    new[..., -1] += stay[..., -1]                                # the last age bin is absorbing (HMM: the only bin)
    new[..., 0] += leave.sum(-1)[:, ::-1]                        # a switch restarts the other side at age 0
    return new


def _back(m, h):
    """Backward step: m = emission * beta of the next step (B, 2, A) -> beta of this step."""
    older = np.concatenate([m[..., 1:], m[..., -1:]], -1)       # m at age + 1 (capped)
    return (1 - h) * older + h * m[:, ::-1, :1]


def posterior(deltas, ev, h, tau, lag=0, batch=64):
    """deltas: list of 1-D margin arrays -> list of P(right) arrays."""
    mu0, mu1, sd = ev
    out = []
    for i in range(0, len(deltas), batch):
        ds = deltas[i:i + batch]
        B, T, A = len(ds), max(len(d) for d in ds), len(h)
        llr = np.zeros((B, T + lag))                             # padding = no evidence
        for j, d in enumerate(ds):
            d = np.asarray(d, float)
            llr[j, :len(d)] = tau * ((d - mu0) ** 2 - (d - mu1) ** 2) / (2 * sd ** 2)
        llr = np.clip(llr, -30, 30)
        em = np.stack([np.exp(-llr / 2), np.exp(llr / 2)], -1)[..., None]      # (B, T + lag, 2, 1)
        alpha = np.empty((B, T, 2, A))
        p = np.zeros((B, 2, A))
        p[:, :, 0] = 0.5
        for t in range(T):
            p = (p if t == 0 else _transition(p, h)) * em[:, t]
            p /= p.sum((1, 2), keepdims=True)
            alpha[:, t] = p
        if lag:                                                  # beta_{t | t+lag} for every t at once
            beta = np.ones((B * T, 2, A), np.float32)           # float32: ~4x faster, same decisions
            em32, h32 = em.astype(np.float32), h.astype(np.float32)
            emf = lambda j: em32[:, j:j + T].reshape(B * T, 2, 1)  # emission at t + j for every t
            for j in range(lag, 0, -1):
                beta = _back(emf(j) * beta, h32)
                beta /= beta.max((1, 2), keepdims=True)
            alpha = alpha * beta.reshape(B, T, 2, A)
        pr = alpha[:, :, 1].sum(-1) / alpha.sum((2, 3))
        out += [pr[j, :len(d)] for j, d in enumerate(ds)]
    return out


class Decoder:
    """Fitted HSMM / HMM decision layer. probs(items) -> P(right) per stream; decide(items) -> 0/1 per stream.
    tau minimises the validation NLL of P(right) (criterion="nll": calibrated probabilities; on AASD the same
    accuracy as criterion="acc")."""

    def __init__(self, train_streams, val_items, step_sec, kind="hsmm", lag_sec=0.0, criterion="nll"):
        self.kind, self.step_sec, self.lag = kind, step_sec, int(round(lag_sec / step_sec))
        self.h, self.dwell = hazard(train_streams, step_sec, kind)
        self.ev = fit_evidence(val_items)
        y = np.concatenate([it["y"] for it in val_items])
        val = {}
        for tau in TAU_GRID:
            p = np.clip(np.concatenate(posterior([it["delta"] for it in val_items], self.ev, self.h, tau, self.lag)),
                        1e-6, 1 - 1e-6)
            val[tau] = {"nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                        "acc": float(np.mean((p > 0.5) == y))}
        self.tau = min(val, key=lambda t: val[t]["nll"] if criterion == "nll" else -val[t]["acc"])
        self.val = val[self.tau]

    def probs(self, items):
        return posterior([it["delta"] for it in items], self.ev, self.h, self.tau, self.lag)

    def decide(self, items):
        return [(p > 0.5).astype(int) for p in self.probs(items)]

    def describe(self):
        return dict(kind=self.kind, lag_s=self.lag * self.step_sec, tau=self.tau, evidence=[float(x) for x in self.ev],
                    **{k: float(v) for k, v in self.dwell.items()})


# (name, kind, lag in s): the HSMM (causal) is the default decision layer; the lagged ones trade latency for accuracy
LAYERS = (("HSMM", "hsmm", 0.0), ("HSMM lag 1 s", "hsmm", 1.0), ("HSMM lag 2 s", "hsmm", 2.0), ("HMM", "hmm", 0.0))


def run_layers(train_streams, val_items, tests, step_sec, tol, layers=LAYERS):
    """tests {key: items} -> {name: {"params", "val": {nll, acc}, key: evaluate() metrics + calibration}}."""
    from sgad_metrics import calibration, evaluate
    out = {}
    for name, kind, lag in layers:
        dec = Decoder(train_streams, val_items, step_sec, kind, lag)
        r = out[name] = {"params": dec.describe(), "val": dec.val}
        for key, items in tests.items():
            probs = dec.probs(items)
            r[key] = evaluate([(it["y"], (p > 0.5).astype(int), it["t"], it["subj"]) for it, p in zip(items, probs)],
                              tol)
            r[key].update(calibration([it["y"] for it in items], probs))
    return out
