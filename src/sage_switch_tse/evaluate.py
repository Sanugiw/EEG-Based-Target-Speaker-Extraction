"""Evaluation of SAGE-switch against switch_tse's switching block on the 144 test listens (stimulus-disjoint).

    python evaluate.py                       # detector signals -> filter variants -> controls -> results/*.md/json
Fits on train/val only (detector on train, filter scalars + selections on val), reports test once. Rows:
  A  switch signal alone (side-free): AUC, event P/R/F1 at a val-tuned threshold, false alarms/min, delay
  B  known start talker + detected switches (isolates the detector from the 'which talker' evidence)
  C  full filter, unknown start: HSMM / switch_tse filter / + SAGE p_sw / + uncertainty / + soft gate  (switch_tse's metrics)
  D  controls: channel-group ablation, 30 s EEG roll, hemisphere mirror
"""
import argparse
import glob
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
import config as C
import data as D
import switching as S
from model import SwitchDetector, mc_switch, soft_gate

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FR = C.EEG_FS // C.POOL


def load_detectors():
    ms = []
    for f in sorted(glob.glob(str(C.CKPT_DIR / "detector_s*.pt")) if not getattr(load_detectors, "only", None) else
                    [str(C.CKPT_DIR / f"detector_s{s}.pt") for s in load_detectors.only]):
        m = SwitchDetector().to(DEV)
        m.load_state_dict(torch.load(f, map_location=DEV))
        ms.append(m.eval())
    assert ms, "train the detector first: python train.py --stage all"
    return ms


@torch.no_grad()
def sage_signals(models, listens, eeg, passes=C.MC_EVAL, transform=None, bs=8):
    """-> p (N, T_grid) mean switch probability, u (N, T_grid) mean dropout std, on the decision grid (causal)."""
    k = np.round(np.asarray(listens[0]["times"]) * FR).astype(int) - 1
    P, U, A = [], [], []
    for i in range(0, len(listens), bs):
        x = torch.from_numpy(eeg[i:i + bs]).to(DEV).float()
        if transform is not None:
            x = transform(x)
        ps, us, As = zip(*[mc_switch(m, x, passes) for m in models])
        P.append(torch.stack(ps).mean(0)[:, k].cpu()); U.append(torch.stack(us).mean(0)[:, k].cpu())
        A.append(torch.stack(As).mean(0)[:, k].cpu())
    return torch.cat(P).numpy(), torch.cat(U).numpy(), torch.cat(A).numpy()


def attach(listens, p, u, a):
    lm = np.load(C.CACHE_DIR / "linmatch.npz")
    for l, pi, ui, ai in zip(listens, p, u, a):
        l["sage_ear"] = ai                                     # alpha logit, > 0 = left talker
        l["lin_margin"] = lm[f"{l['subject']}_t{l['trial']}"]
        l["sage_p"] = pi
        l["sage_logit"] = np.log(np.clip(pi, 1e-5, 1 - 1e-5) / (1 - np.clip(pi, 1e-5, 1 - 1e-5)))
        l["sage_unc"] = ui


# ================================================================ A / B: the switch signal itself
def auc_after_switch(listens, key, lo, hi):
    """Steps with a true switch in (t - hi, t - lo] vs all other steps (switch_tse's diagnosis uses lo=0, hi=1 s)."""
    y, s = [], []
    for l in listens:
        d = l["times"][:, None] - l["switch_t"][None]
        y.append(((d > lo) & (d <= hi)).any(1)); s.append(l[key])
    y, s = np.concatenate(y), np.concatenate(s)
    return float(roc_auc_score(y, s))


def event_metrics(listens, key, thr, refr):
    n_m, n_p, n_g, lat, mins = 0, 0, 0, [], 0.0
    for l in listens:
        ev = S.detect_events(l[key], l["times"], thr, refr)
        m, la = S.event_match(l["switch_t"], ev)
        n_m, n_p, n_g, lat, mins = n_m + m, n_p + len(ev), n_g + len(l["switch_t"]), lat + la, mins + 56 / 60
    prec, rec = n_m / max(n_p, 1), n_m / max(n_g, 1)
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), false_per_min=(n_p - n_m) / mins,
                delay_s=float(np.mean(lat)) if lat else float("nan"), events_per_trial=n_p / len(listens))


def tune_threshold(val, key, refr=2.0):
    s = np.concatenate([l[key] for l in val])
    grid = np.quantile(s, np.linspace(0.80, 0.995, 25))
    return max(grid, key=lambda t: event_metrics(val, key, t, refr)["f1"]), refr


def known_start(listens, key, thr, refr):
    mems = []
    for l in listens:
        start = int(l["target"][np.flatnonzero(l["valid"])[0]] < 0.5)          # TRUE first talker (diagnostic upper bound)
        mems.append(S.switch_tracker(S.detect_events(l[key], l["times"], thr, refr), l["times"], start))
    d = S.decision_metrics(listens, mems)
    o = S.oracle_sisdr(listens, mems, [np.ones_like(m, float) for m in mems])
    return dict(acc=d["acc"], acc_right=d["acc_right"], sw_f1=d["sw_f1"], false_per_trial=d["false_per_trial"],
                hard_si_sdri=o["si_sdri"])


# ================================================================ C: the filter
def select(listens, p_lefts):
    best = None
    for th in C.COMMIT_GRID:
        for rf in C.REFRACTORY_GRID_S:
            tracks = [S.memory_track(p, l["times"], th, rf) for l, p in zip(listens, p_lefts)]
            s = S.oracle_sisdr(listens, [m for m, _ in tracks], [np.ones_like(m, float) for m, _ in tracks])["si_sdr"]
            if best is None or s > best[2]:
                best = (th, rf, s, tracks)
    return best


def gate_weights(listens, tracks, tau0, lam, mu, gamma):
    ws = []
    for l, (_, po) in zip(listens, tracks):
        ws.append(soft_gate(torch.from_numpy(po), torch.from_numpy(l["sage_p"]), torch.from_numpy(l["sage_unc"]),
                            tau0, lam, mu, gamma).numpy())
    return ws


def run_variant(name, haz_keys, unc_key, train, val, test, soft=False, ev_keys=("node_margin",)):
    filt, dwell, nll = S.fit_filter(train, val, haz_keys, unc_key, DEV, ev_keys)
    pv, pt = S.posterior(filt, val, haz_keys, unc_key, DEV, ev_keys), S.posterior(filt, test, haz_keys, unc_key, DEV, ev_keys)
    th, rf, _, tv = select(val, pv)
    tt = [S.memory_track(p, l["times"], th, rf) for l, p in zip(test, pt)]
    mems = [m for m, _ in tt]
    res = dict(params=dict(theta=th, refractory_s=rf), val_nll=nll, decisions=S.decision_metrics(test, mems, pt),
               oracle_hard=S.oracle_sisdr(test, mems, [np.ones_like(m, float) for m in mems]),
               filter=dict(beta=filt.log_beta.exp().tolist(), w_h=filt.w_h.tolist(), b_h=float(filt.b_h),
                           kappa=torch.nn.functional.softplus(filt.kappa).tolist()))
    if soft:                                                    # SAGE's switch-aware temperature gate, grid on val
        best = None
        for lam in (0.0, 2.0, 5.0):
            for mu in (0.0, 5.0, 20.0):
                for gam in (0.5, 1.0, 2.0):
                    s = S.oracle_sisdr(val, [m for m, _ in tv], gate_weights(val, tv, C.TAU0, lam, mu, gam))["si_sdr"]
                    if best is None or s > best[0]:
                        best = (s, lam, mu, gam)
        _, lam, mu, gam = best
        res["gate_params"] = dict(tau0=C.TAU0, lam=lam, mu=mu, gamma=gam)
        res["oracle_gated"] = S.oracle_sisdr(test, mems, gate_weights(test, tt, C.TAU0, lam, mu, gam))
    else:
        gam = max(C.GAMMA_GRID, key=lambda g: S.oracle_sisdr(val, [m for m, _ in tv], [
            np.ones_like(po) if g == 0 else np.clip(1 - 2 * po, 0, 1) ** g for _, po in tv])["si_sdr"])
        res["gate_params"] = dict(gamma=gam)
        res["oracle_gated"] = S.oracle_sisdr(test, mems, [np.ones_like(po) if gam == 0 else np.clip(1 - 2 * po, 0, 1) ** gam
                                                          for _, po in tt])
    d = res["decisions"]
    print(f"  {name}: acc {100 * d['acc']:.1f} %  flip-free {100 * d['acc_up_to_flip']:.1f} %  Sw-F1 {d['sw_f1']:.3f}  "
          f"pf-F1 {d['sw_f1_polarity_free']:.3f}  false/trial {d['false_per_trial']:.1f}  hard {res['oracle_hard']['si_sdri']:+.2f}  "
          f"gated {res['oracle_gated']['si_sdri']:+.2f}", flush=True)
    return res, filt


def baseline(name, test, mems):
    res = dict(decisions=S.decision_metrics(test, mems),
               oracle_hard=S.oracle_sisdr(test, mems, [np.ones_like(m, float) for m in mems]))
    d = res["decisions"]
    print(f"  {name}: acc {100 * d['acc']:.1f} %  Sw-F1 {d['sw_f1']:.3f}  false/trial {d['false_per_trial']:.1f}  "
          f"hard {res['oracle_hard']['si_sdri']:+.2f}", flush=True)
    return res


# ================================================================ D: controls (detector level, fixed val threshold)
def controls(models, test, eeg_test, thr, refr):
    ch = {n: [i for i, c in enumerate(C.CHANNELS) if c in g] for n, g in dict(
        frontal_eog={"FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8", "FT7", "FT8"},
        central_motor={"FC3", "FC1", "FCZ", "FC2", "FC4", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP1", "CPZ", "CP2", "CP4"},
        temporal={"T7", "T8", "TP7", "TP8", "FT7", "FT8", "P7", "P8"},
        occipital={"PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "O1", "OZ", "O2", "CB1", "CB2"}).items()}
    tf = {"none": None, "roll 30 s (EEG vs wrong time)": lambda x: torch.roll(x, 30 * C.EEG_FS, -1),
          "hemisphere mirror": lambda x: x[:, torch.as_tensor(C.MIRROR_PERM, device=x.device)]}
    for n, idx in ch.items():
        def f(x, idx=idx):
            x = x.clone(); x[:, idx] = 0
            return x
        tf[f"zero {n} ({len(idx)} ch)"] = f
    out = {}
    for name, t in tf.items():
        p, u, al = sage_signals(models, test, eeg_test, passes=5, transform=t)
        for l, pi, ai in zip(test, p, al):
            l['_a'] = ai
            l["_p"] = np.log(np.clip(pi, 1e-5, 1 - 1e-5) / (1 - np.clip(pi, 1e-5, 1 - 1e-5)))
        ea = float(roc_auc_score(np.concatenate([l["target"][l["valid"]] > 0.5 for l in test]), np.concatenate([l["_a"][l["valid"]] for l in test])))
        out[name] = dict(auc_0_3s=auc_after_switch(test, "_p", 0, 3.0), ear_auc=ea, **event_metrics(test, "_p", thr, refr))
        print(f"  control {name}: switch AUC {out[name]['auc_0_3s']:.3f}  F1 {out[name]['f1']:.3f}  | ear AUC {ea:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default="sage_switch")
    ap.add_argument("--no-controls", action="store_true")
    a = ap.parse_args()
    load_detectors.only = a.seeds
    torch.manual_seed(C.SEED)
    listens = D.load_evidence(D.load_listens())
    eeg = D.load_eeg(listens)
    models = load_detectors()
    print(f"{len(models)} detector(s)")
    p, u, al = sage_signals(models, listens, eeg)
    attach(listens, p, u, al)
    C.OUT_DIR.mkdir(exist_ok=True)
    np.savez_compressed(C.CACHE_DIR / f"signals_{a.tag}.npz", p=p, u=u, alpha=al, keys=np.array([f"{l['subject']}_t{l['trial']}" for l in listens]))
    sp = {s: [i for i, l in enumerate(listens) if l["split"] == s] for s in ("train", "val", "test")}
    train, val, test = ([listens[i] for i in sp[s]] for s in ("train", "val", "test"))
    res = {}

    print("A/B  switch signal alone")
    res["signal"] = {}
    for name, key in (("NODE_V2 hazard h(t)", "node_haz"), ("SAGE-switch p_sw", "sage_logit")):
        thr, refr = tune_threshold(val, key)
        res["signal"][name] = dict(auc_0_1s=auc_after_switch(test, key, 0, 1.0), auc_0_3s=auc_after_switch(test, key, 0, 3.0),
                                   auc_0_3s_train=auc_after_switch(train, key, 0, 3.0), auc_0_3s_val=auc_after_switch(val, key, 0, 3.0),
                                   threshold=float(thr), events=event_metrics(test, key, thr, refr),
                                   known_start=known_start(test, key, thr, refr))
        r = res["signal"][name]
        print(f"  {name}: AUC(0-1s) {r['auc_0_1s']:.3f}  AUC(0-3s) train/val/test {r['auc_0_3s_train']:.3f}/{r['auc_0_3s_val']:.3f}/{r['auc_0_3s']:.3f}  "
              f"F1 {r['events']['f1']:.3f}  P {r['events']['precision']:.2f} R {r['events']['recall']:.2f}  "
              f"known-start acc {100 * r['known_start']['acc']:.1f} %  hard {r['known_start']['hard_si_sdri']:+.2f} dB", flush=True)

    res["evidence_auc"] = {}
    for nm, key in (("NODE_V2 margin", "node_margin"), ("ridge envelope decoder", "lin_margin"), ("SAGE alpha (ear)  [lateralised]", "sage_ear")):
        r = {}
        for sn, ls in (("train", train), ("val", val), ("test", test)):
            y = np.concatenate([l["target"][l["valid"]] > 0.5 for l in ls]); s_ = np.concatenate([l[key][l["valid"]] for l in ls])
            r[sn] = float(roc_auc_score(y, s_))
        for gn, lo, hi in (("mix001-030", 1, 30), ("mix031-060", 31, 60)):
            ls = [l for l in test if lo <= int(l["mix_file"][4:7]) <= hi]
            r["test_" + gn] = float(roc_auc_score(np.concatenate([l["target"][l["valid"]] > 0.5 for l in ls]),
                                                  np.concatenate([l[key][l["valid"]] for l in ls])))
        res["evidence_auc"][nm] = r
        print(f"  which-talker AUC {nm}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    print("C  full filter (unknown start)")
    res["filter"] = {}
    NM, LM, EAR = "node_margin", "lin_margin", "sage_ear"
    for name, hk, uk, soft, evk in (
            ("HSMM (no EEG hazard)", [], None, False, (NM,)),
            ("switch_tse filter (NODE_V2 hazard + margin)  [baseline]", ["node_haz"], None, False, (NM,)),
            ("SAGE-switch p_sw + NODE_V2 margin", ["sage_logit"], None, False, (NM,)),
            ("SAGE-switch + uncertainty + soft gate; side-free evidence (NODE_V2 + ridge decoder)", ["sage_logit"], "sage_unc", True, (NM, LM)),
            ("[lateralised] switch_tse hazard + alpha ear evidence", ["node_haz"], None, False, (NM, EAR)),
            ("[lateralised] SAGE-switch + uncertainty + soft gate + alpha ear evidence", ["sage_logit"], "sage_unc", True, (NM, LM, EAR))):
        res["filter"][name], _ = run_variant(name, hk, uk, train, val, test, soft, evk)
    res["filter"]["Window sign (2 s margin)"] = baseline("window sign", test, [(l["node_margin"] < 0).astype(int) for l in test])
    res["filter"]["Window sign (alpha ear)  [lateralised]"] = baseline("window sign alpha", test, [(l["sage_ear"] < 0).astype(int) for l in test])
    res["filter"]["Oracle labels"] = baseline("oracle labels", test, [(l["target"] < 0.5).astype(int) for l in test])

    if not a.no_controls:
        print("D  controls")
        thr, refr = tune_threshold(val, "sage_logit")
        res["controls"] = controls(models, test, eeg[sp["test"]], np.float64(thr), refr)

    (C.OUT_DIR / f"{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"-> {C.OUT_DIR / (a.tag + '.json')}")


if __name__ == "__main__":
    main()
