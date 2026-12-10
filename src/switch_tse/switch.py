"""Switching module: stay/switch semi-Markov filter + talker memory, tested with an oracle extractor.

    python switch.py                    # fit on the validation listens, evaluate on test -> results/switch_tse/
    python switch.py --run conv_s1_fs   # evidence from another NODE_V2 run (python evidence.py --run ... first)
    python switch.py --evidence node    # matching evidence: node (NODE_V2 2 s margin), sgad (FCTNet 1 s margin,
                                        # out of fold), both (default; one learned weight per source)

The filter tracks P(the listener attends the other talker than the one in memory). With two talkers the joint
(talker, dwell age) posterior is the same as a left/right hidden semi-Markov model, so it is computed in the
left/right frame and read relative to the memory; a commit only relabels "same" and "other" (exact, no reset):

  transition  P(switch at this step | age a) = sigmoid(h0[a] + w_h * h(t) + b_h)
              h0: dwell-age hazard, initialised from a gamma fit to the TRAINING labels' segment durations and
              learned (kept smooth and near the fit); h(t): NODE_V2's EEG hazard (z-scored), w_h = b_h = 0 in the
              "hsmm" variant (= the classical HSMM, the baseline)
  evidence    log-likelihood ratio sum_k beta_k * m_k(t), m_k = a matcher margin (memory talker - other talker):
              NODE_V2's over the last 2 s and/or SGAD's FCTNet over 1 s windows (each listen decoded by the LOAO
              fold that never saw its stimulus).
              Symmetric (no offset): a mono mixture gives no side, so the filter cannot use the louder-left prior
  memory      commit a switch when P(other) > theta and the last commit is >= refractory s old
  guidance    w(t) = max(0, 1 - 2 P(other)) ** gamma; output = (1 - w) mixture + w memory talker (the oracle
              stand-in for confidence-gated guidance: w = 1 extracts, w = 0 returns the mixture). gamma = 0: hard

Fitted on the validation listens (out of NODE_V2's training set, so the evidence is as reliable as on test):
the filter weights by BCE of P(left) through the forward recursion, then theta / refractory / gamma by the
validation SI-SDR of the oracle output. Reported on test: accuracy of the memory (balanced, attend-left, attend-
right), Sw-F1, false and all switches per trial, switch delay, NLL, and oracle SI-SDR(i) per attention segment.
"""
import argparse
import json
import math
import re

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.signal import resample_poly

import config as C


# ================================================================ data
def load_listens():
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    for l in listens:
        want = "test" if l["trial_id"] in C.TEST_TRIALS else ("val" if l["trial_id"] in C.VAL_TRIALS else "train")
        assert l["split"] == want, (l["subject"], l["trial"], l["split"], want)
        lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
        for a, b, side in l["segments"]:
            lab[a:b] = side
        l["labels"] = lab
    return listens


def load_evidence(listens, run, evidence="both"):
    ev = np.load(C.CACHE_DIR / f"evidence_{run}.npz")
    sg = np.load(C.CACHE_DIR / f"evidence_sgad_{C.SGAD_RUN}.npz") if evidence != "node" else None
    for l in listens:
        key = f"{l['subject']}_t{l['trial']}"
        for name in ("margin", "haz", "target", "valid", "times"):
            l[name] = ev[f"{key}__{name}"]
        l["g"] = ev[f"{key}__g"] if f"{key}__g" in ev.files else None
        l["valid"] = l["valid"] > 0.5
        l["node_margin"] = l["margin"]
        if sg is not None:
            l["sgad_margin"] = sg[f"{key}__delta"]
        l["ev"] = np.stack([l[f"{k}_margin"] for k in (("node", "sgad") if evidence == "both" else (evidence,))], -1)
    return listens


def batch(listens, keys=("ev", "haz", "target", "valid")):
    return {k: torch.from_numpy(np.stack([l[k] for l in listens]).astype(np.float32)) for k in keys}


def dwell_steps(listens):
    """Completed attention segments (not the last one of a listen, cut by the trial end), in decision steps."""
    runs = [(b - a) / C.EEG_FS / C.DEC_HOP_S for l in listens for a, b, _ in l["segments"][:-1]]
    return np.asarray(runs, float)


def gamma_hazard_logits(listens):
    r = dwell_steps(listens)
    k, theta = r.mean() ** 2 / r.var(), r.var() / r.mean()
    A = int(math.ceil(C.MAX_AGE_S / C.DEC_HOP_S))
    surv = stats.gamma.sf(np.arange(A + 1), k, scale=theta)
    h = np.clip(1.0 - surv[1:] / np.maximum(surv[:-1], 1e-12), 1e-6, 1 - 1e-6)
    return np.log(h / (1 - h)).astype(np.float32), dict(gamma_shape=k, gamma_scale_s=theta * C.DEC_HOP_S,
                                                        mean_dwell_s=r.mean() * C.DEC_HOP_S)


# ================================================================ filter
class StaySwitchFilter(nn.Module):
    def __init__(self, h0_logits, haz_mean, haz_std, beta0, use_hazard=True):
        super().__init__()
        self.register_buffer("h0_init", torch.as_tensor(h0_logits))
        self.h0 = nn.Parameter(torch.as_tensor(h0_logits).clone())
        self.w_h = nn.Parameter(torch.zeros(()), requires_grad=use_hazard)
        self.b_h = nn.Parameter(torch.zeros(()), requires_grad=use_hazard)
        self.log_beta = nn.Parameter(torch.log(torch.as_tensor(beta0, dtype=torch.float32)))
        self.register_buffer("haz_mu", torch.tensor(float(haz_mean)))
        self.register_buffer("haz_sd", torch.tensor(float(haz_std)))

    def hazard(self, haz):                                       # (B, T) -> (B, T, A) switch probability per age
        z = (haz - self.haz_mu) / self.haz_sd
        return torch.sigmoid(self.h0[None, None] + (self.w_h * z + self.b_h)[..., None])

    def forward(self, ev, haz):
        """ev (B, T, K) margins (left - right) -> P(left) (B, T), causal (each step uses evidence up to itself)."""
        B, T, _ = ev.shape
        h = self.hazard(haz)
        llr = (ev * self.log_beta.exp()).sum(-1).clamp(-30, 30)
        p = ev.new_zeros(B, 2, self.h0.numel())
        p[:, :, 0] = 0.5
        out = []
        for t in range(T):
            if t:
                ht = h[:, t][:, None]                            # (B, 1, A)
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
    nll = -(target * p.log() + (1 - target) * (1 - p).log())
    return (nll * valid).sum() / valid.sum()


def fit_filter(train, val, use_hazard, device):
    h0, dwell = gamma_hazard_logits(train)
    haz = np.concatenate([l["haz"] for l in train])
    vb = {k: v.to(device) for k, v in batch(val).items()}
    m, tg, vd = vb["ev"], vb["target"], vb["valid"]
    left, right = (tg > 0.5) & (vd > 0), (tg < 0.5) & (vd > 0)
    beta0 = []                                                   # symmetric LDA slope per source, halved because
    for k in range(m.shape[-1]):                                 # the sources are not independent
        mu0, mu1 = m[..., k][left].mean(), m[..., k][right].mean()
        sd2 = 0.5 * (m[..., k][left].var() + m[..., k][right].var())
        beta0.append(float(max((mu0 - mu1) / sd2, 1e-2)) / m.shape[-1])
    filt = StaySwitchFilter(h0, haz.mean(), haz.std(), beta0, use_hazard).to(device)
    opt = torch.optim.Adam([p for p in filt.parameters() if p.requires_grad], lr=C.FIT_LR)
    for step in range(C.FIT_STEPS):
        loss = bce(filt(m, vb["haz"]), tg, vd) + filt.regulariser()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == C.FIT_STEPS - 1:
            beta = " ".join(f"{b:.1f}" for b in filt.log_beta.exp().tolist())
            print(f"    step {step:3d}  val NLL {loss.item():.4f}  beta {beta}  "
                  f"w_h {filt.w_h.item():+.3f}  b_h {filt.b_h.item():+.3f}", flush=True)
    return filt.eval(), dwell


@torch.no_grad()
def posterior(filt, listens, device):
    b = {k: v.to(device) for k, v in batch(listens, ("ev", "haz")).items()}
    return filt(b["ev"], b["haz"]).cpu().numpy()


# ================================================================ talker memory + guidance
def memory_track(p_left, times, theta, refractory_s):
    """P(left) (T,) -> memory talker (0 = left, 1 = right) per step and P(other than memory)."""
    mem, last, out_mem, out_other = int(p_left[0] < 0.5), -1e9, [], []
    for t, pl in zip(times, p_left):
        p_other = pl if mem == 1 else 1 - pl
        if p_other > theta and t - last >= refractory_s:
            mem, last, p_other = 1 - mem, t, 1 - p_other
        out_mem.append(mem)
        out_other.append(p_other)
    return np.array(out_mem), np.array(out_other)


def guidance(p_other, gamma):
    return np.ones_like(p_other) if gamma == 0 else np.clip(1 - 2 * p_other, 0, 1) ** gamma


# ================================================================ metrics
def _switches(side, valid, times):
    return [(times[n], side[n]) for n in range(1, len(side)) if valid[n] and valid[n - 1] and side[n] != side[n - 1]]


def decision_metrics(listens, mems, p_lefts=None):
    corr, sides, n_match, n_pred, n_gt, lat, nll = [], [], 0, 0, 0, [], []
    for l, mem, pl in zip(listens, mems, p_lefts if p_lefts is not None else [None] * len(listens)):
        v, true = l["valid"], (l["target"] < 0.5).astype(int)
        corr.append((mem == true)[v]); sides.append(true[v])
        gt, pr = _switches(true, v, l["times"]), _switches(mem, np.ones_like(v), l["times"])
        used = set()
        for tg, sg in gt:
            for k, (tp, spd) in enumerate(pr):
                if k not in used and tg <= tp <= tg + C.SWITCH_TOL_S and spd == sg:
                    used.add(k); lat.append(tp - tg)
                    break
        n_match, n_pred, n_gt = n_match + len(used), n_pred + len(pr), n_gt + len(gt)
        if pl is not None:
            p = np.clip(pl, 1e-5, 1 - 1e-5)
            y = l["target"]
            nll.append((-(y * np.log(p) + (1 - y) * np.log(1 - p)))[v])
    corr, sides = np.concatenate(corr), np.concatenate(sides)
    per = {s: float(corr[sides == s].mean()) for s in (0, 1)}
    out = dict(acc=float(np.mean([per[0], per[1]])), acc_left=per[0], acc_right=per[1],
               sw_f1=2 * n_match / max(n_pred + n_gt, 1), switches_per_trial=n_pred / len(listens),
               false_per_trial=(n_pred - n_match) / len(listens), true_per_trial=n_gt / len(listens),
               delay_s=float(np.mean(lat)) if lat else float("nan"))
    if nll:
        out["nll"] = float(np.concatenate(nll).mean())
    return out


def _si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-8) * ref
    return 10 * np.log10((proj @ proj + 1e-8) / ((est - proj) @ (est - proj) + 1e-8))


_AUDIO = {}


def audio8k(mix_file):
    """(2, N) at 8 kHz, loudness-normalised (C.NORMALIZE): row 0 = left talker, row 1 = right talker."""
    if mix_file not in _AUDIO:
        from data import load_norm
        _AUDIO[mix_file] = resample_poly(load_norm(mix_file), C.METRIC_SR, C.SR, axis=1).astype(np.float32)
    return _AUDIO[mix_file]


def segments_of(l):
    """True attention segments >= MIN_SEG_S that start after the first decision: [(a, b, side)] at 8 kHz."""
    x = audio8k(l["mix_file"])
    n = min(x.shape[1], int(C.TRIAL_SAMPLES / C.EEG_FS * C.METRIC_SR))
    t = np.arange(n) / C.METRIC_SR
    lab = l["labels"][np.minimum((t * C.EEG_FS).astype(int), C.TRIAL_SAMPLES - 1)]
    lab = np.where(t >= l["times"][0], lab, -1)
    bounds = np.flatnonzero(np.diff(np.concatenate([[-2], lab, [-2]])) != 0)
    return [(a, b, int(lab[a])) for a, b in zip(bounds[:-1], bounds[1:])
            if lab[a] >= 0 and b - a >= C.MIN_SEG_S * C.METRIC_SR]


def oracle_sisdr(listens, mems, ws):
    """Output (1 - w) mixture + w memory talker; decision n holds from times[n] to times[n + 1]."""
    out, mix = [], []
    for l, mem, w in zip(listens, mems, ws):
        x = audio8k(l["mix_file"])
        for a, b, side in segments_of(l):
            t = np.arange(a, b) / C.METRIC_SR
            k = np.clip(np.searchsorted(l["times"], t, side="right") - 1, 0, len(mem) - 1)
            m, g = mem[k], w[k]
            ref, xm = x[side, a:b], x[0, a:b] + x[1, a:b]
            y = (1 - g) * xm + g * np.where(m == 0, x[0, a:b], x[1, a:b])
            out.append(_si_sdr(y, ref)); mix.append(_si_sdr(xm, ref))
    cap = C.SI_SDR_CAP
    v, mx = np.clip(out, -cap, cap), np.clip(mix, -cap, cap)
    return dict(si_sdr=float(v.mean()), si_sdri=float((v - mx).mean()), si_sdr_mixture=float(mx.mean()),
                n_segments=len(v))


# ================================================================ main
def select(listens, p_lefts):
    """theta / refractory / gamma by the oracle SI-SDR on these (validation) listens."""
    best_hard, grid = None, []
    for th in C.COMMIT_GRID:
        for rf in C.REFRACTORY_GRID_S:
            tracks = [memory_track(p, l["times"], th, rf) for l, p in zip(listens, p_lefts)]
            mems = [m for m, _ in tracks]
            s = oracle_sisdr(listens, mems, [np.ones_like(m, float) for m in mems])["si_sdr"]
            grid.append((th, rf, s))
            if best_hard is None or s > best_hard[2]:
                best_hard = (th, rf, s, tracks)
    th, rf, _, tracks = best_hard
    gam = max(C.GAMMA_GRID, key=lambda g: oracle_sisdr(listens, [m for m, _ in tracks],
                                                        [guidance(po, g) for _, po in tracks])["si_sdr"])
    return dict(theta=th, refractory_s=rf, gamma=gam)


def run_variant(name, filt, val, test, device):
    pv, pt = posterior(filt, val, device), posterior(filt, test, device)
    hp = select(val, pv)
    tracks = [memory_track(p, l["times"], hp["theta"], hp["refractory_s"]) for l, p in zip(test, pt)]
    mems = [m for m, _ in tracks]
    y = np.concatenate([l["target"][l["valid"]] for l in val])
    pvv = np.clip(np.concatenate([q[l["valid"]] for q, l in zip(pv, val)]), 1e-5, 1 - 1e-5)
    res = dict(params=hp, val_nll=float(-np.mean(y * np.log(pvv) + (1 - y) * np.log(1 - pvv))),
               decisions=decision_metrics(test, mems, pt),
               oracle_hard=oracle_sisdr(test, mems, [np.ones_like(m, float) for m in mems]),
               oracle_gated=oracle_sisdr(test, mems, [guidance(po, hp["gamma"]) for _, po in tracks]))
    if filt is not None:
        res["filter"] = dict(beta=filt.log_beta.exp().tolist(), w_h=float(filt.w_h), b_h=float(filt.b_h))
    print(f"  {name}: acc {100 * res['decisions']['acc']:.1f} %  Sw-F1 {res['decisions']['sw_f1']:.3f}  false/trial "
          f"{res['decisions']['false_per_trial']:.1f}  hard {res['oracle_hard']['si_sdri']:+.2f} dB  gated "
          f"{res['oracle_gated']['si_sdri']:+.2f} dB  ({hp})", flush=True)
    return res


def baseline(name, test, mems):
    res = dict(decisions=decision_metrics(test, mems),
               oracle_hard=oracle_sisdr(test, mems, [np.ones_like(m, float) for m in mems]))
    print(f"  {name}: acc {100 * res['decisions']['acc']:.1f} %  Sw-F1 {res['decisions']['sw_f1']:.3f}  false/trial "
          f"{res['decisions']['false_per_trial']:.1f}  hard {res['oracle_hard']['si_sdri']:+.2f} dB", flush=True)
    return res


def table(results, run, evidence):
    src = {"node": f"NODE_V2 `{run}`", "sgad": f"SGAD `{C.SGAD_RUN}` (out of fold)",
           "both": f"NODE_V2 `{run}` + SGAD `{C.SGAD_RUN}`"}[evidence]
    rows = [f"## Switching module with an oracle extractor (matching evidence: {src}; hazard: NODE_V2; test listens)",
            "",
            "Memory accuracy = the talker in memory is the attended one (balanced over attend-left / attend-right; "
            "attend-right is the honest number). Oracle output = (1 - w) mixture + w memory talker, SI-SDRi per true "
            "attention segment at 8 kHz.", "",
            "| Decision layer | Accuracy | Attend-right | Sw-F1 | False switches / trial | Switches / trial | Delay (s) "
            "| Hard SI-SDRi (dB) | Gated SI-SDRi (dB) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        d = r["decisions"]
        gated = f"{r['oracle_gated']['si_sdri']:+.2f}" if "oracle_gated" in r else "–"
        rows.append(f"| {name} | {100 * d['acc']:.1f} % | {100 * d['acc_right']:.1f} % | {d['sw_f1']:.3f} | "
                    f"{d['false_per_trial']:.1f} | {d['switches_per_trial']:.1f} | {d['delay_s']:.2f} | "
                    f"{r['oracle_hard']['si_sdri']:+.2f} | {gated} |")
    n = next(iter(results.values()))["decisions"]["true_per_trial"]
    rows += ["", f"True switches per trial: {n:.1f}. Mixture SI-SDR: "
                 f"{next(iter(results.values()))['oracle_hard']['si_sdr_mixture']:.2f} dB."]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=C.SWITCH_RUN, help="evidence file: evidence_<run>.npz in the cache folder")
    ap.add_argument("--evidence", choices=["node", "sgad", "both"], default="node")
    args = ap.parse_args()
    torch.manual_seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    listens = load_evidence(load_listens(), args.run, args.evidence)
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    print(f"{len(train)} train / {len(val)} val / {len(test)} test listens")

    results, filters = {}, {}
    for name, use_h in (("HSMM (no EEG hazard)", False), ("Stay/switch filter + EEG hazard", True)):
        print(f"fitting {name} on the validation listens")
        filt, dwell = fit_filter(train, val, use_h, device)
        filters[name] = filt
        results[name] = run_variant(name, filt, val, test, device)
        results[name]["dwell_prior"] = dwell
    if test[0]["g"] is not None:                                # the Stage-1 filter before its validation refit
        results["Stage-1 filter, no refit (P > 0.5)"] = baseline("Stage-1 filter, no refit", test,
                                                                  [(l["g"] < 0.5).astype(int) for l in test])
    results["Window sign (2 s margin)"] = baseline("window sign", test,
                                                          [(l["node_margin"] < 0).astype(int) for l in test])
    if args.evidence != "node":
        results["Window sign (SGAD 1 s margin)"] = baseline("window sign SGAD", test,
                                                            [(l["sgad_margin"] < 0).astype(int) for l in test])
    results["Oracle labels"] = baseline("oracle labels", test, [(l["target"] < 0.5).astype(int) for l in test])

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    base = C.OUT_DIR / f"switch_oracle_{args.run}_{args.evidence}"
    with open(base.with_suffix(".json"), "w") as f:
        json.dump(results, f, indent=1)
    text = table(results, args.run, args.evidence)
    base.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    torch.save({k: v.state_dict() for k, v in filters.items()}, C.CKPT_DIR / f"filter_{args.run}_{args.evidence}.pt")
    print("\n" + text + f"\n-> {base}.md / .json")


if __name__ == "__main__":
    main()
