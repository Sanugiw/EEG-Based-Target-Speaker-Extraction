"""When does attention actually switch, relative to the key press? (label-shift scan)

    python switch_timing.py                    # linear decoder on all listens (CPU, ~10 min; reconstructions cached)
    python switch_timing.py --deep gru_mel     # + cross-check with a trained encoder on the test split (GPU, ~1 min)

Why: the deep model's press-locked margin crosses zero ~0.75 s after the press, but that analysis uses causal 1 s
windows stamped at their END (+0.5 s) and e(t) lags speech by the learned 0.25 s, so a switch exactly at the press
would also appear at +0.75 s. Here everything is on the SPEECH time axis with CENTRED windows, so no delay is added.

Method
  decoder   backward model as in linear.py: 1-8 Hz EEG at lags 0..0.5 s -> broadband envelope, ridge lam = 1, one
            decoder per subject. 6 folds by stimulus: every listen is reconstructed by a decoder that never saw its
            stimulus. Trained only on samples >= 3 s from any 179/184 marker: it assumes nothing about switch timing.
  events    real side changes (not a trial's first marker, not same-side repeats) with no other marker within 4 s
            before or after. Margin m(t) = r(recon, new talker) - r(recon, old talker) in centred windows.
  scan      for delta in -2..+3 s, windows centred in [-3, +3] s are labelled "new" if t > delta, else "old";
            accuracy(delta). The best delta is where the labels match the EEG best.
  fit       mean margin = a + b * ramp(t; delta = midpoint, width), smoothed by the window.
  stats     bootstrap over subjects -> 95% CI; delta per subject; switches to left vs right separately.
  controls  recovery: the same events with the press moved +0.75 s must come out 0.75 s earlier.
            null: fake presses in the middle of long stable stretches (no switch): no step expected.
            motor: common mode (r_new + r_old) / 2 around real presses vs fake presses.
Outputs: results/Encoder_NODE/switch_timing/{summary.json, switch_timing.png, recon.npz}
"""
import argparse
import json
import time

import numpy as np

import config as C
from data import Store
from linear import FS, N_LAG, lagged, prep_eeg, prep_env, score_listens, solve

BAND, LAM, N_FOLDS = (1.0, 8.0), 1.0, 6
TRAIN_GAP_S = 3.0                       # decoder training samples are this far from any marker
CLEAR_S = 4.0                           # no other marker within this many seconds of a used switch
EPOCH_S = 6.0                           # curves are cut from -EPOCH_S to +EPOCH_S around the press
SCAN_RANGE_S, SCAN_STEP = 3.0, 4        # scan windows centred in [-3, 3] s, every 4 samples (1/16 s)
DELTAS = np.round(np.arange(-2.0, 3.0 + 1e-9, 0.125), 3)
FIT_RANGE_S = 4.0
FIT_DELTAS = np.arange(-2.0, 3.0 + 1e-9, 1 / FS)
FIT_WIDTHS = np.arange(0.0, 2.0 + 1e-9, 0.125)
WINDOWS_S = (1.0, 0.5)                  # centred window lengths (main = 1 s)
RECOVERY_S = 0.75
N_BOOT, SEED = 2000, 0
OUT = C.OUT_DIR / "switch_timing"
E = int(EPOCH_S * FS)
TGRID = np.arange(-E, E + 1) / FS


# ================================================================ events
def marker_list(l):
    """[(time in 64 Hz samples, side)] of every 179/184 marker of a listen (segment starts)."""
    return [(s / 2, side) for s, _, side in l["segments"]]


def switch_events(l):
    """Real side changes with CLEAR_S of quiet on both sides -> [(t64, old_side, new_side)]."""
    mk, ev = marker_list(l), []
    for i in range(1, len(mk)):
        t, side = mk[i]
        if side == mk[i - 1][1] or t - mk[i - 1][0] < CLEAR_S * FS:
            continue
        if i + 1 < len(mk) and mk[i + 1][0] - t < CLEAR_S * FS:
            continue
        ev.append((t, mk[i - 1][1], side))
    return ev


def null_events(l, T):
    """Fake presses in the middle of stable stretches >= 2 * CLEAR_S long: (t64, attended, other)."""
    mk = marker_list(l) + [(T - N_LAG, None)]
    ev = []
    for (a, side), (b, _) in zip(mk[:-1], mk[1:]):
        if b - a >= 2 * CLEAR_S * FS:
            ev.append(((a + b) / 2, side, 1 - side))
    return ev


def train_mask(l, T):
    """Known label and >= TRAIN_GAP_S from every marker."""
    lab = l["labels"][::2][:T]
    t = np.arange(T)
    dist = np.min(np.abs(t[:, None] - np.array([m for m, _ in marker_list(l)])[None]), 1)
    return (lab >= 0) & (dist >= TRAIN_GAP_S * FS)


# ================================================================ decoder (cross-validated by stimulus)
def reconstruct_all(store):
    """Out-of-fold reconstruction for every listen -> {listen index: (T,) float32}."""
    env = {k: prep_env(f, BAND) for k, f in store.feats.items()}
    triggers = sorted({l["trigger"] for l in store.listens})
    fold = {trg: i % N_FOLDS for i, trg in enumerate(triggers)}
    recon, D = {}, C.N_CH * N_LAG
    for s in store.subjects:
        t0 = time.time()
        idx = [i for i, l in enumerate(store.listens) if l["subject"] == s]
        X = {i: lagged(prep_eeg(store.eeg[s][store.listens[i]["trial"]], BAND)) for i in idx}
        xtx, xty = np.zeros((N_FOLDS, D, D)), np.zeros((N_FOLDS, D))
        for i in idx:
            l = store.listens[i]
            T = X[i].shape[0]
            m = train_mask(l, T)
            lab = l["labels"][::2][:T]
            Xm = X[i][m]
            k = fold[l["trigger"]]
            xtx[k] += Xm.T @ Xm
            xty[k] += Xm.T @ env[l["trigger"]][lab[m], np.flatnonzero(m)]
        tot_xx, tot_xy = xtx.sum(0), xty.sum(0)
        for k in range(N_FOLDS):
            w = solve(tot_xx - xtx[k], tot_xy - xty[k], LAM)
            for i in idx:
                if fold[store.listens[i]["trigger"]] == k:
                    recon[i] = (X[i] @ w).astype(np.float32)
        print(f"  {s}: {len(idx)} listens reconstructed ({time.time() - t0:.0f} s)", flush=True)
    return recon, env


# ================================================================ centred-window correlations and curves
def centred_corr(r, env, h):
    """r (T,), env (2, T) -> (2, T): Pearson in windows [t - h, t + h]; nan where the window leaves valid data
    (edges, and the last N_LAG samples whose lagged EEG runs past the trial end)."""
    n, T = 2 * h + 1, len(r)

    def wsum(x):
        c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1)], -1)
        out = np.full(x.shape, np.nan)
        out[..., h:T - h] = c[..., n:] - c[..., :-n]
        return out

    r, env = r.astype(np.float64), env.astype(np.float64)
    sr, se = wsum(r), wsum(env)
    cov = wsum(env * r) - sr * se / n
    vr = wsum(r * r) - sr ** 2 / n
    ve = wsum(env * env) - se ** 2 / n
    out = cov / np.sqrt(np.clip(vr * ve, 1e-12, None))
    out[:, T - N_LAG - h:] = np.nan
    return out


def cut(x, t64, shift_s=0.0):
    c = int(round(t64 + shift_s * FS))
    if c - E < 0 or c + E + 1 > len(x):
        return None
    seg = x[c - E:c + E + 1]
    return None if np.isnan(seg).any() else seg


def build_curves(store, recon, env, h):
    """Margins (towards the new talker) and common mode around real, shifted (recovery) and fake presses."""
    out = {k: [] for k in ("real", "recovery", "real_cm", "null", "null_cm")}
    meta = {"real": [], "null": []}
    for i, l in enumerate(store.listens):
        r = recon[i]
        cc = centred_corr(r, env[l["trigger"]], h)
        for t64, old, new in switch_events(l):
            m, rec, cm = cut(cc[new] - cc[old], t64), cut(cc[new] - cc[old], t64, RECOVERY_S), \
                cut((cc[new] + cc[old]) / 2, t64)
            if m is None or rec is None:
                continue
            out["real"].append(m); out["recovery"].append(rec); out["real_cm"].append(cm)
            meta["real"].append((store.subj_idx[l["subject"]], new, i, t64))
        for t64, att, other in null_events(l, len(r)):
            m, cm = cut(cc[other] - cc[att], t64), cut((cc[other] + cc[att]) / 2, t64)
            if m is None:
                continue
            out["null"].append(m); out["null_cm"].append(cm)
            meta["null"].append((store.subj_idx[l["subject"]], other, i, t64))
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in meta.items()}


# ================================================================ estimators (on per-subject aggregates, so bootstraps are cheap)
class Estimator:
    def __init__(self, h):
        sel = np.abs(TGRID) <= SCAN_RANGE_S + 1e-9
        self.scan_t = TGRID[sel][::SCAN_STEP]
        self.scan_sel = np.flatnonzero(sel)[::SCAN_STEP]
        self.fit_sel = np.abs(TGRID) <= FIT_RANGE_S + 1e-9
        t = TGRID[self.fit_sel]
        box = np.ones(2 * h + 1) / (2 * h + 1)
        rows, self.params = [], []
        for w in FIT_WIDTHS:
            for d in FIT_DELTAS:
                ramp = np.clip((t - d) / w + 0.5, 0, 1) if w > 0 else (t > d) + 0.5 * np.isclose(t, d)
                rows.append(np.convolve(np.pad(ramp.astype(float), h, mode="edge"), box, "valid"))
                self.params.append((d, w))
        phi = np.array(rows)
        self.phi_c = phi - phi.mean(1, keepdims=True)
        self.phi_n = (self.phi_c ** 2).sum(1)
        self.params = np.array(self.params)

    def aggregates(self, curves, subj, n_subj):
        """Per-subject sums: scan numerators / denominators (n_subj, n_delta), curve sums (n_subj, n_t), counts."""
        ms = curves[:, self.scan_sel]
        num, den = np.zeros((n_subj, len(DELTAS))), np.zeros((n_subj, len(DELTAS)))
        for j, d in enumerate(DELTAS):
            keep = ~np.isclose(self.scan_t, d)
            new = self.scan_t > d
            correct = np.where(new[None], ms > 0, ms < 0)[:, keep].sum(1)
            np.add.at(num[:, j], subj, correct)
            np.add.at(den[:, j], subj, keep.sum())
        csum = np.zeros((n_subj, curves.shape[1]))
        np.add.at(csum, subj, curves)
        return dict(num=num, den=den, csum=csum, n=np.bincount(subj, minlength=n_subj).astype(float))

    def fit(self, y):
        yf = y[self.fit_sel]
        num = self.phi_c @ (yf - yf.mean())
        score = np.where(num > 0, num ** 2 / self.phi_n, -np.inf)
        k = int(np.argmax(score))
        if not np.isfinite(score[k]):
            return np.nan, np.nan, 0.0
        return float(self.params[k, 0]), float(self.params[k, 1]), float(num[k] / self.phi_n[k])

    def estimate(self, agg, w):
        """Subject weights w -> scan accuracy curve, argmax delta, fitted delta / width / amplitude, step, mean curve."""
        acc = (w @ agg["num"]) / (w @ agg["den"])
        y = (w @ agg["csum"]) / (w @ agg["n"])
        d, width, b = self.fit(y)
        post = y[(TGRID >= 1) & (TGRID <= 3)].mean()
        pre = y[(TGRID >= -3) & (TGRID <= -1)].mean()
        return dict(acc=acc, scan_delta=float(DELTAS[int(np.argmax(acc))]), fit_delta=d, width=width, amp=b,
                    step=float(post - pre), curve=y)


def boot_weights(present, rng):
    """Resample the subjects that have events, with replacement -> weight vectors (N_BOOT, n_subj)."""
    ids = np.flatnonzero(present)
    W = np.zeros((N_BOOT, len(present)))
    for b in range(N_BOOT):
        np.add.at(W[b], rng.choice(ids, len(ids)), 1.0)
    return W


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [np.nan, np.nan]


def analyse(est, curves, subj, n_subj, W):
    agg = est.aggregates(curves, subj, n_subj)
    point = est.estimate(agg, np.ones(n_subj))
    boots = [est.estimate(agg, w) for w in W]
    res = {k: point[k] for k in ("scan_delta", "fit_delta", "width", "amp", "step")}
    for k in ("scan_delta", "fit_delta", "width", "step"):
        res[k + "_ci"] = ci([b[k] for b in boots])
    res["acc_curve"] = point["acc"].tolist()
    res["acc_ci"] = np.percentile([b["acc"] for b in boots], [2.5, 97.5], axis=0).tolist()
    res["mean_curve"] = point["curve"].tolist()
    res["curve_ci"] = np.percentile([b["curve"] for b in boots], [2.5, 97.5], axis=0).tolist()
    res["n_events"] = int(len(curves))
    return res, agg, boots


# ================================================================ deep-model cross-check (test split)
def deep_curves(run, h):
    import torch
    from evaluate import find_checkpoint
    from model import System

    path, _ = find_checkpoint(run, None)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    store = Store(ck.get("speech", "mel"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    system = System(len(store.subjects), store.n_feat, ck["core"]).to(device).eval()
    system.load_state_dict(ck["model"])
    lag_w = torch.softmax(system.matcher.lag_logits.detach().cpu(), 0).numpy()
    lag_s = float((lag_w * np.array(system.matcher.lags)).sum() / C.MODEL_FS)
    win, n0 = 2 * h + 1, system.enc.n_init
    listens = store.split("test")
    curves, subj = [], []
    with torch.no_grad():
        for i in range(0, len(listens), C.EVAL_BATCH):
            chunk = listens[i:i + C.EVAL_BATCH]
            b = store.full_batch(chunk)
            eeg, sp, sj = (torch.from_numpy(b[k]).to(device) for k in ("eeg", "sp", "subj"))
            out = system.enc(eeg, sj)
            sc = system.matcher(out["e"], system.speech(sp), win, 1).cpu().numpy()     # (B, 2, nW)
            # window k covers e frames [k, k + win): centre on the speech axis = (n0 + k + h) / 64 - lag
            tc = (n0 + np.arange(sc.shape[-1]) + h) / C.MODEL_FS - lag_s
            for j, l in enumerate(chunk):
                for t64, old, new in switch_events(l):
                    p = t64 / FS
                    if p - EPOCH_S < tc[0] or p + EPOCH_S > tc[-1]:
                        continue
                    curves.append(np.interp(p + TGRID, tc, sc[j, new] - sc[j, old]))
                    subj.append(store.subj_idx[l["subject"]])
    return np.array(curves), np.array(subj), dict(checkpoint=str(path), lag_s=lag_s)


# ================================================================ report
def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = res["windows"]["1.0"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    for key, col, lab in (("real", "C0", "real switches"), ("null", "0.5", "fake presses (no switch)")):
        r = main[key]
        a.plot(TGRID, r["mean_curve"], color=col, label=lab)
        a.fill_between(TGRID, *r["curve_ci"], color=col, alpha=0.2)
    if "deep" in res:
        a.plot(TGRID, res["deep"]["mean_curve"], color="C3", lw=1, label=f"deep ({res['deep']['run']}), test only")
    a.axvline(0, color="k", ls=":", lw=1)
    a.axvline(main["real"]["fit_delta"], color="C0", ls="--", lw=1)
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="time from key press (s, speech time)", ylabel="r(new) - r(old)",
          title=f"Margin, centred 1 s windows; fitted switch {main['real']['fit_delta']:+.2f} s "
                f"[{main['real']['fit_delta_ci'][0]:+.2f}, {main['real']['fit_delta_ci'][1]:+.2f}]")
    a.legend(fontsize=8)
    a = ax[0, 1]
    for key, col in (("real", "C0"), ("recovery", "C2")):
        r = main[key]
        a.plot(DELTAS, 100 * np.array(r["acc_curve"]), color=col,
               label="real" if key == "real" else f"press moved +{RECOVERY_S} s (recovery)")
        a.fill_between(DELTAS, *(100 * np.array(r["acc_ci"])), color=col, alpha=0.2)
    a.axvline(0, color="k", ls=":", lw=1)
    a.set(xlabel="assumed switch time relative to press, delta (s)", ylabel="accuracy of windows within +/-3 s (%)",
          title="Label-shift scan")
    a.legend(fontsize=8)
    a = ax[1, 0]
    ps = [p for p in main["per_subject"] if np.isfinite(p["fit_delta"])]
    a.scatter([p["fit_delta"] for p in ps], range(len(ps)), s=[4 * p["n_events"] ** 0.7 for p in ps], color="C0")
    a.set_yticks(range(len(ps)), [p["subject"] for p in ps], fontsize=7)
    a.axvspan(*main["real"]["fit_delta_ci"], color="C0", alpha=0.15, label="group 95% CI")
    a.axvline(0, color="k", ls=":", lw=1)
    a.set(xlabel="fitted switch time (s)", title="Per subject (dot size ~ number of switches)")
    a.legend(fontsize=8)
    a = ax[1, 1]
    for key, col, lab in (("real_cm", "C0", "real presses"), ("null_cm", "0.5", "fake presses")):
        a.plot(TGRID, main[key]["mean_curve"], color=col, label=lab)
        a.fill_between(TGRID, *main[key]["curve_ci"], color=col, alpha=0.2)
    a.axvline(0, color="k", ls=":", lw=1)
    a.set(xlabel="time from press (s)", ylabel="(r(new) + r(old)) / 2", title="Motor check: common mode")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", default=None, help="also check with this Encoder_NODE run on the test split, e.g. gru_mel")
    ap.add_argument("--recompute", action="store_true", help="ignore the cached reconstructions")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    store = Store("env")
    n_subj = len(store.subjects)
    cache = OUT / "recon.npz"
    if cache.exists() and not args.recompute:
        z = np.load(cache)
        recon = {int(k): z[k] for k in z.files}
        env = {k: prep_env(f, BAND) for k, f in store.feats.items()}
        print(f"loaded {len(recon)} reconstructions from {cache}")
    else:
        print(f"reconstructing {len(store.listens)} listens ({N_FOLDS} folds by stimulus, decoder trained "
              f">= {TRAIN_GAP_S} s from markers)")
        recon, env = reconstruct_all(store)
        np.savez(cache, **{str(k): v for k, v in recon.items()})

    # sanity: the usual 1 s matching accuracy with these out-of-fold decoders (linear.py test: ~53 %)
    order = sorted(recon)
    sanity = score_listens([recon[i] for i in order], [env[store.listens[i]["trigger"]] for i in order],
                           [store.listens[i]["labels"][::2] for i in order], wins=(1.0, 4.0))
    print(f"sanity: out-of-fold matching accuracy 1 s {100 * sanity['match_1.0s']['balanced']:.1f} %, "
          f"4 s {100 * sanity['match_4.0s']['balanced']:.1f} %")

    res = dict(config=dict(band=BAND, lam=LAM, folds=N_FOLDS, train_gap_s=TRAIN_GAP_S, clear_s=CLEAR_S,
                           deltas=DELTAS.tolist(), tgrid_step=1 / FS, epoch_s=EPOCH_S, n_boot=N_BOOT,
                           recovery_s=RECOVERY_S),
               sanity={k: v["balanced"] for k, v in sanity.items()}, windows={})
    W = None
    for win_s in WINDOWS_S:
        h = int(round(win_s * FS / 2))
        curves, meta = build_curves(store, recon, env, h)
        subj, new_side = meta["real"][:, 0].astype(int), meta["real"][:, 1].astype(int)
        nsubj_null = meta["null"][:, 0].astype(int)
        if W is None:
            W = boot_weights(np.bincount(subj, minlength=n_subj) > 0, rng)
        est = Estimator(h)
        out = {}
        out["real"], agg, boots = analyse(est, curves["real"], subj, n_subj, W)
        out["recovery"], _, boots_rec = analyse(est, curves["recovery"], subj, n_subj, W)
        shift = [b["fit_delta"] - r["fit_delta"] for b, r in zip(boots, boots_rec)]
        out["recovered_shift"] = dict(value=out["real"]["fit_delta"] - out["recovery"]["fit_delta"], ci=ci(shift),
                                      expected=RECOVERY_S)
        out["null"], _, _ = analyse(est, curves["null"], nsubj_null, n_subj, W)
        out["real_cm"], _, _ = analyse(est, curves["real_cm"], subj, n_subj, W)
        out["null_cm"], _, _ = analyse(est, curves["null_cm"], nsubj_null, n_subj, W)
        cm = lambda r: np.array(r["mean_curve"])[(TGRID >= 0) & (TGRID <= 1.5)].mean() - \
            np.array(r["mean_curve"])[(TGRID >= -3) & (TGRID <= -1.5)].mean()
        out["motor_dip"] = dict(real=float(cm(out["real_cm"])), null=float(cm(out["null_cm"])))
        out["direction"] = {}
        for side, name in ((0, "to_left"), (1, "to_right")):
            m = new_side == side
            r, _, _ = analyse(est, curves["real"][m], subj[m], n_subj, W)
            out["direction"][name] = {k: r[k] for k in ("fit_delta", "fit_delta_ci", "scan_delta", "scan_delta_ci",
                                                         "n_events")}
        out["per_subject"] = []
        for s in range(n_subj):
            w = np.eye(n_subj)[s]
            if agg["n"][s] == 0:
                continue
            e = est.estimate(agg, w)
            out["per_subject"].append(dict(subject=store.subjects[s], n_events=int(agg["n"][s]),
                                           fit_delta=e["fit_delta"], scan_delta=e["scan_delta"]))
        res["windows"][str(win_s)] = out
        r = out["real"]
        print(f"\n== centred {win_s} s windows: {r['n_events']} switches from {int((agg['n'] > 0).sum())} subjects, "
              f"{out['null']['n_events']} fake presses")
        print(f"  fitted switch time   {r['fit_delta']:+.3f} s  95% CI [{r['fit_delta_ci'][0]:+.3f}, "
              f"{r['fit_delta_ci'][1]:+.3f}]  (transition width {r['width']:.2f} s)")
        print(f"  scan best delta      {r['scan_delta']:+.3f} s  95% CI [{r['scan_delta_ci'][0]:+.3f}, "
              f"{r['scan_delta_ci'][1]:+.3f}]")
        print(f"  margin step post-pre {r['step']:+.4f}  CI [{r['step_ci'][0]:+.4f}, {r['step_ci'][1]:+.4f}]   "
              f"null: {out['null']['step']:+.4f}  CI [{out['null']['step_ci'][0]:+.4f}, {out['null']['step_ci'][1]:+.4f}]")
        rs = out["recovered_shift"]
        print(f"  recovery (+{RECOVERY_S} s) found {rs['value']:+.3f} s  CI [{rs['ci'][0]:+.3f}, {rs['ci'][1]:+.3f}]")
        for name, d in out["direction"].items():
            print(f"  {name:9s} {d['fit_delta']:+.3f} s  CI [{d['fit_delta_ci'][0]:+.3f}, {d['fit_delta_ci'][1]:+.3f}]"
                  f"  n={d['n_events']}")
        print(f"  motor check: common-mode change 0-1.5 s vs baseline: real {out['motor_dip']['real']:+.4f}, "
              f"fake {out['motor_dip']['null']:+.4f}")
        print("  per subject: " + " ".join(f"{p['subject']}:{p['fit_delta']:+.2f}" for p in out["per_subject"]))

    if args.deep:
        h = int(round(1.0 * FS / 2))
        curves, subj, info = deep_curves(args.deep, h)
        est = Estimator(h)
        Wd = boot_weights(np.bincount(subj, minlength=n_subj) > 0, rng)
        r, _, _ = analyse(est, curves, subj, n_subj, Wd)
        res["deep"] = dict(run=args.deep, **info, **{k: r[k] for k in ("fit_delta", "fit_delta_ci", "scan_delta",
                                                                      "scan_delta_ci", "step", "step_ci", "n_events",
                                                                      "mean_curve", "curve_ci")})
        print(f"\n== deep {args.deep} (test split, e(t) shifted back by its learned lag {info['lag_s']:.3f} s, centred 1 s)")
        print(f"  {r['n_events']} switches: fitted switch {r['fit_delta']:+.3f} s  CI [{r['fit_delta_ci'][0]:+.3f}, "
              f"{r['fit_delta_ci'][1]:+.3f}]  scan {r['scan_delta']:+.3f} s")

    with open(OUT / "summary.json", "w") as f:
        json.dump(res, f, indent=1)
    plot(res, OUT / "switch_timing.png")
    print(f"\n-> {OUT / 'summary.json'}\n-> {OUT / 'switch_timing.png'}")


if __name__ == "__main__":
    main()
