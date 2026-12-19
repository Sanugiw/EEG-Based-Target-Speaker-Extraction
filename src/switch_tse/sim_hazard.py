"""Simulation: how much would a better switch detector help the stay/switch block?

    python sim_hazard.py     # -> results/switch_tse/v2/hazard_sim.md / .json (GPU)

The EEG hazard h(t) is replaced by a synthetic switch signal of set quality: a bump over the 1 s after each true
switch plus noise (smoothed like the real hazard), scaled to a target AUC (steps within 1 s after a true switch vs
all others; the real NODE_V2 hazard is measured the same way). The matching margin stays today's NODE_V2 margin
(AUC 0.55). For each switch-signal quality the filter is refitted and theta / refractory / gamma re-chosen on validation (switch.py), then scored on test with
test_switch.score.
"""
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import config as C
import switch as S
from test_switch import RUN, calibrate, fit_and_test, score, set_margin, synth_parts, true_side

HAZ_Q = ("real", 0.85, 0.90, 0.95, 0.99)
MARGINS = ("node",)                                         # today's NODE_V2 margin only (no per-subject adaptation)
K = int(1.0 / C.DEC_HOP_S)                                     # 1 s after a switch


def after_switch(l):
    k = np.zeros(len(l["times"]), np.float32)
    for tg, _ in S._switches(true_side(l), l["valid"], l["times"]):
        k[(l["times"] >= tg) & (l["times"] < tg + 1.0)] = 1.0
    return k


def haz_auc(listens):
    y = np.concatenate([after_switch(l)[l["valid"]] for l in listens])
    h = np.concatenate([l["haz"][l["valid"]] for l in listens])
    return float(roc_auc_score(y, h))


def haz_parts(listens, rng):
    out = []
    for l in listens:
        n = len(l["times"])
        noise = np.convolve(rng.standard_normal(n + 3), np.ones(4) / 2, "valid")   # ~1 s smoothing, unit variance
        out.append((after_switch(l), noise[:n]))
    return out


def set_haz(listens, parts, mu):
    for l, (k, noise) in zip(listens, parts):
        l["haz"] = (mu * k + noise).astype(np.float32)


def cal_haz(val, parts, q):
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        set_haz(val, parts, mid)
        lo, hi = (mid, hi) if haz_auc(val) < q else (lo, mid)
    return (lo + hi) / 2


def main():
    torch.manual_seed(C.SEED)
    device = "cuda"
    rng = np.random.default_rng(C.SEED + 5)
    res = {}
    for mg in MARGINS:
        for hq in HAZ_Q:
            listens = S.load_evidence(S.load_listens(), RUN, C.LOOP_EVIDENCE)
            sp = {s: [l for l in listens if l["split"] == s] for s in ("train", "val", "test")}
            real_haz_auc = haz_auc(sp["test"])
            if mg != "node":
                parts = synth_parts(listens, np.random.default_rng(C.SEED))
                pm = {id(l): p for l, p in zip(listens, parts)}
                mu = calibrate(sp["val"], [pm[id(l)] for l in sp["val"]], mg)
                for s in sp.values():
                    set_margin(s, [pm[id(l)] for l in s], mu)
            if hq != "real":
                hp_ = {id(l): p for l, p in zip(listens, haz_parts(listens, rng))}
                mu = cal_haz(sp["val"], [hp_[id(l)] for l in sp["val"]], hq)
                for s in sp.values():
                    set_haz(s, [hp_[id(l)] for l in s], mu)
            mems, hp, f = fit_and_test(sp["train"], sp["val"], sp["test"], device)
            key = f"margin {mg} | hazard {hq}"
            res[key] = dict(score(sp["test"], mems), params=hp, haz_auc_test=haz_auc(sp["test"]),
                            real_haz_auc=real_haz_auc, w_h=float(f.w_h), beta=float(f.log_beta.exp()))
            r = res[key]
            print(f"{key}: hazard AUC {r['haz_auc_test']:.2f}  balanced acc {100 * r['balanced_acc']:.1f} %  "
                  f"caught {100 * r['recall']:.0f} %  precision {100 * r['precision']:.0f} %  "
                  f"false/min {r['false_per_min']:.1f}", flush=True)

    md = ["## Simulation: a better switch detector (test listens)", "",
          "Hazard AUC: steps within 1 s after a true switch vs all other steps. Matching margin: today's NODE_V2 "
          "(AUC 0.55 per 2 s).", "",
          "| Matching margin | Switch signal | Hazard AUC | Right talker (balanced) | Switches caught | Precision "
          "| False alarms / min | Clean stays |", "|---|---|---|---|---|---|---|---|"]
    for key, r in res.items():
        mg, hq = (p.split(" ", 1)[1] for p in key.split(" | "))
        md.append(f"| {'NODE_V2 (0.55)' if mg == 'node' else 'synthetic ' + mg} | "
                  f"{'NODE_V2 (today)' if hq == 'real' else 'synthetic'} | {r['haz_auc_test']:.2f} | "
                  f"{100 * r['balanced_acc']:.1f} % | {100 * r['recall']:.0f} % | {100 * r['precision']:.0f} % | "
                  f"{r['false_per_min']:.1f} | {100 * r['stays_clean']:.0f} % |")
    (C.OUT_DIR / "hazard_sim.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (C.OUT_DIR / "hazard_sim.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
