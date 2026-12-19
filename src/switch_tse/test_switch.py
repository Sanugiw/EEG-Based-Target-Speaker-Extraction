"""Test of the stay/switch block alone, scored like a classifier against the true attention labels (test listens).

    python test_switch.py             # -> results/switch_tse/v2/switch_block_test.md / .json (GPU, ~10 min)

Every 0.25 s the block says which talker is attended (the talker in memory) and whether it switches now.
Scored on the 144 test listens (from 4 s on, valid steps only):
  which talker   per-step classification left / right: confusion matrix, accuracy, balanced accuracy
  switches       a true switch is caught when the block switches the same way within SWITCH_TOL_S (5 s) after it
                 (one-to-one); precision, recall, F1, missed switches, false alarms per minute, delay
  stays          share of true attention segments (>= 4 s) without a false switch inside them

Part A, the block as used in the closed loop: NODE_V2 evidence (LOOP_RUN), its filter and theta / refractory from
switch.py (fitted on validation). Reference rows: never switch, and the 2 s window sign without the filter.
Part B, a controlled check of the block itself: the EEG margin is replaced by a synthetic margin made from the true
labels, at set qualities (per-window AUC 0.55 = today's EEG, up to 1.0); the real NODE_V2 hazard is kept. The
synthetic margin copies the real one's form: the share of the last 2 s attending the memory talker, plus noise
averaged over the same 2 s window, scaled to the target AUC on the validation listens. For each quality the filter
is refitted and theta / refractory / gamma re-chosen on validation, exactly as switch.py does, then tested.
One more row: today's EEG margin with a perfect switch signal (hazard = 1 within 0.5 s after a true switch).
If the block tracks attention well once the evidence is good, the block works and the evidence is the limit.
"""
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import config as C
import switch as S

RUN = "node_pretrained"                                       # the evidence the closed loop uses (evaluate.loop_run)
FILTER = "Stay/switch filter + EEG hazard"
QUALITIES = (0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00)
WIN = int(C.DEC_WIN_S / C.DEC_HOP_S)                          # 8 steps = the margin's 2 s window
MIN_STAY_S = 4.0


# ================================================================ scoring
def true_side(l):
    return (l["target"] < 0.5).astype(int)                    # 0 = left, 1 = right (as memory_track)


def score(listens, mems):
    """mems: per listen, the memory talker per step (0 left / 1 right) -> classification metrics."""
    cm = np.zeros((2, 2), int)                                # rows: true left / right, columns: predicted
    tp = fn = fp = 0
    delays, stays_ok, stays_n, minutes = [], 0, 0, 0.0
    for l, mem in zip(listens, mems):
        v, y, t = l["valid"], true_side(l), l["times"]
        np.add.at(cm, (y[v], mem[v]), 1)
        minutes += v.sum() * C.DEC_HOP_S / 60
        gt = S._switches(y, v, t)
        pr = S._switches(mem, np.ones_like(v), t)
        used = set()
        for tg, sg in gt:
            hit = next((k for k, (tp_, sp) in enumerate(pr)
                        if k not in used and tg <= tp_ <= tg + C.SWITCH_TOL_S and sp == sg), None)
            if hit is None:
                fn += 1
            else:
                used.add(hit); tp += 1; delays.append(pr[hit][0] - tg)
        fp += len(pr) - len(used)
        bounds = [t[0]] + [g for g, _ in gt] + [t[-1]]        # true stays between switches
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < MIN_STAY_S:
                continue
            stays_n += 1
            # a false switch inside the stay: a block switch after the 5 s grace period that matched no true switch
            stays_ok += not any(a + C.SWITCH_TOL_S < p < b and k not in used for k, (p, _) in enumerate(pr))
    rec_l, rec_r = cm[0, 0] / max(cm[0].sum(), 1), cm[1, 1] / max(cm[1].sum(), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(confusion=cm.tolist(), acc=float(np.trace(cm) / cm.sum()), balanced_acc=float((rec_l + rec_r) / 2),
                acc_left=float(rec_l), acc_right=float(rec_r),
                switches_true=tp + fn, caught=tp, missed=fn, false_alarms=fp,
                precision=float(prec), recall=float(rec), f1=float(2 * prec * rec / max(prec + rec, 1e-9)),
                false_per_min=float(fp / minutes), delay_s=float(np.median(delays)) if delays else float("nan"),
                switches_per_min=float((tp + fp) / minutes), true_per_min=float((tp + fn) / minutes),
                stays_clean=float(stays_ok / max(stays_n, 1)), stays_n=stays_n)


def margin_auc(listens):
    y = np.concatenate([l["target"][l["valid"]] > 0.5 for l in listens])
    m = np.concatenate([l["ev"][..., 0][l["valid"]] for l in listens])
    return float(roc_auc_score(y, m))


# ================================================================ synthetic evidence
def synth_parts(listens, rng):
    """Per listen: the share of the last 2 s attending the left talker (in -1..1) and noise averaged over 2 s."""
    out = []
    for l in listens:
        s = np.where(l["target"] > 0.5, 1.0, -1.0) * l["valid"]
        k = np.ones(WIN) / WIN
        sig = np.convolve(s, k)[:len(s)]
        noise = np.convolve(rng.standard_normal(len(s) + WIN - 1), k, "valid") * np.sqrt(WIN)
        out.append((sig, noise))
    return out


def set_margin(listens, parts, mu):
    for l, (sig, noise) in zip(listens, parts):
        l["ev"] = (mu * sig + noise).astype(np.float32)[:, None]


def calibrate(val, parts, auc):
    if auc >= 0.999:
        return 1e3
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        set_margin(val, parts, mid)
        lo, hi = (mid, hi) if margin_auc(val) < auc else (lo, mid)
    return (lo + hi) / 2


# ================================================================ runs
def fit_and_test(train, val, test, device):
    filt, _ = S.fit_filter(train, val, True, device)
    pv, pt = S.posterior(filt, val, device), S.posterior(filt, test, device)
    hp = S.select(val, pv)
    mems = [S.memory_track(p, l["times"], hp["theta"], hp["refractory_s"])[0] for l, p in zip(test, pt)]
    return mems, hp, filt


def loaded_filter(device):
    """The filter the closed loop uses (switch.py --run RUN --evidence node), with its theta / refractory."""
    h0 = np.zeros(int(np.ceil(C.MAX_AGE_S / C.DEC_HOP_S)), np.float32)
    filt = S.StaySwitchFilter(h0, 0.0, 1.0, [1.0]).to(device)
    sd = torch.load(C.CKPT_DIR / f"filter_{RUN}_{C.LOOP_EVIDENCE}.pt", map_location=device, weights_only=False)[FILTER]
    filt.load_state_dict(sd)
    hp = json.load(open(C.OUT_DIR / f"switch_oracle_{RUN}_{C.LOOP_EVIDENCE}.json"))[FILTER]["params"]
    return filt.eval(), hp


def row(name, r, auc=None, hp=None):
    return (f"| {name} | {'' if auc is None else f'{auc:.2f}'} | {100 * r['acc']:.1f} % | {100 * r['balanced_acc']:.1f} % "
            f"| {r['caught']} / {r['switches_true']} ({100 * r['recall']:.0f} %) | {100 * r['precision']:.0f} % | "
            f"{r['f1']:.2f} | {r['false_per_min']:.1f} | {r['delay_s']:.1f} | {100 * r['stays_clean']:.0f} % |")


def main():
    torch.manual_seed(C.SEED)
    device = "cuda"
    listens = S.load_evidence(S.load_listens(), RUN, C.LOOP_EVIDENCE)
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    res = {}

    # ---------------------------------------------------------------- Part A: the block as used in the loop
    filt, hp = loaded_filter(device)
    pt = S.posterior(filt, test, device)
    mems = [S.memory_track(p, l["times"], hp["theta"], hp["refractory_s"])[0] for l, p in zip(test, pt)]
    real_auc = margin_auc(test)
    res["A"] = {"stay/switch block (as in the loop)": dict(score(test, mems), params=hp, auc=real_auc),
                "window sign, no filter": dict(score(test, [(l["ev"][..., 0] < 0).astype(int) for l in test]),
                                               auc=real_auc),
                "never switch (first decision held)": score(test, [np.full(len(m), m[0]) for m in mems]),
                "true labels (check of the scoring)": score(test, [true_side(l) for l in test])}
    print("Part A done:", {k: round(v["balanced_acc"], 3) for k, v in res["A"].items()}, flush=True)

    # ---------------------------------------------------------------- Part B: synthetic evidence of set quality
    rng = np.random.default_rng(C.SEED)
    parts = {id(l): p for l, p in zip(listens, synth_parts(listens, rng))}
    pv_, pt_, ptr = ([parts[id(l)] for l in x] for x in (val, test, train))
    res["B"] = {}
    for q in QUALITIES:
        mu = calibrate(val, pv_, q)
        for ls, pp in ((train, ptr), (val, pv_), (test, pt_)):
            set_margin(ls, pp, mu)
        mems, hp, f = fit_and_test(train, val, test, device)
        res["B"][f"{q:.2f}"] = dict(score(test, mems), params=hp, auc_val=q, auc_test=margin_auc(test),
                                    beta=float(f.log_beta.exp()), w_h=float(f.w_h))
        print(f"  synthetic AUC {q:.2f}: balanced acc {100 * res['B'][f'{q:.2f}']['balanced_acc']:.1f} %, "
              f"switch F1 {res['B'][f'{q:.2f}']['f1']:.2f}", flush=True)

    # today's EEG margin + a perfect switch signal
    listens = S.load_evidence(S.load_listens(), RUN, C.LOOP_EVIDENCE)
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    for l in listens:
        h = np.zeros(len(l["times"]), np.float32)
        for tg, _ in S._switches(true_side(l), l["valid"], l["times"]):
            h[(l["times"] >= tg) & (l["times"] < tg + 0.5)] = 1.0
        l["haz"] = h
    mems, hp, f = fit_and_test(train, val, test, device)
    res["perfect_hazard"] = dict(score(test, mems), params=hp, auc=margin_auc(test), w_h=float(f.w_h))

    # ---------------------------------------------------------------- report
    hdr = ["| Decision layer | Margin AUC | Which talker: accuracy | Balanced | Switches caught | Precision | F1 "
           "| False alarms / min | Delay (s) | Clean stays |", "|---|---|---|---|---|---|---|---|---|---|"]
    a = res["A"]["stay/switch block (as in the loop)"]
    cm = np.array(a["confusion"])
    md = ["## Test of the stay/switch block (144 test listens, decisions every 0.25 s)", "",
          "A switch is caught when the block switches the same way within 5 s after the true switch. Clean stays: "
          f"true attention segments of at least {MIN_STAY_S:.0f} s with no false switch inside them. Margin AUC: how "
          "well the matching evidence alone separates the talkers per 2 s window (0.5 = chance).", "",
          "### A. The block as used in the closed loop (NODE_V2 evidence)", ""] + hdr
    md += [row(k, v, v.get("auc")) for k, v in res["A"].items()]
    md += ["", f"Confusion matrix of the block (steps; rows = true talker, columns = talker in memory): "
               f"left → left {cm[0, 0]}, left → right {cm[0, 1]}, right → left {cm[1, 0]}, right → right {cm[1, 1]}. "
               f"True switches: {a['true_per_min']:.1f} / min; the block switches {a['switches_per_min']:.1f} / min. "
               f"Settings: theta {a['params']['theta']}, refractory {a['params']['refractory_s']} s.", "",
           "### B. Controlled check: synthetic matching evidence of set quality (real NODE_V2 hazard)", ""] + hdr
    md += [row("synthetic margin" + (" (= today's EEG)" if k == "0.55" else " (perfect)" if k == "1.00" else ""),
               v, v["auc_test"]) for k, v in res["B"].items()]
    md += [row("today's EEG margin + perfect switch signal", res["perfect_hazard"], res["perfect_hazard"]["auc"])]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / "switch_block_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (C.OUT_DIR / "switch_block_test.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
