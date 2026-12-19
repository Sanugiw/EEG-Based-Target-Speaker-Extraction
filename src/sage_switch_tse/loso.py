"""Leave-subjects-out test of the SAGE-switch detector (detector level; no filter).

18 subjects -> 6 folds of 3 held-out subjects. For each fold the detector (one seed) is trained on the TRAIN stimuli of the
other 15 subjects, stopped on the VAL stimuli of those same 15 subjects, its event threshold is tuned on those val listens,
and it is tested on the held-out subjects' TEST stimuli: new listeners AND new stimuli. Compared with the 'seen-subject'
ensemble (results/final.json protocol) on exactly the same listens. NODE_V2's hazard is shown for reference only: NODE_V2
was trained on all 18 subjects (incl. a per-subject adapter), so it is NOT unseen for these listeners.
    python loso.py        -> results/loso.json
"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
import config as C
import data as D
import evaluate as E
import train as T
from model import SwitchDetector

FOLDS = [[f"S{i}" for i in range(k, 19, 6)] for k in range(1, 7)]            # {1,7,13}, {2,8,14}, ...


def ear_auc(ls, key="sage_ear"):
    return float(roc_auc_score(np.concatenate([l["target"][l["valid"]] > 0.5 for l in ls]),
                               np.concatenate([l[key][l["valid"]] for l in ls])))


def main():
    listens = D.load_evidence(D.load_listens())
    eeg = D.load_eeg(listens)
    seen = np.load(C.CACHE_DIR / "signals_final.npz")
    seen_p, seen_a = dict(zip(seen["keys"], seen["p"])), dict(zip(seen["keys"], seen["alpha"]))
    res = dict(folds=[], per_subject={})
    for f, held in enumerate(FOLDS):
        tr_idx = [i for i, l in enumerate(listens) if l["subject"] not in held]
        te_idx = [i for i, l in enumerate(listens) if l["subject"] in held and l["split"] == "test"]
        va_idx = [i for i in tr_idx if listens[i]["split"] == "val"]
        tag = f"loso{f}"
        ck = C.CKPT_DIR / f"detector_{tag}.pt"
        if not ck.exists():
            best = T.train_detector(0, [listens[i] for i in tr_idx], eeg[tr_idx], verbose=False, tag=tag)
            print(f"fold {f} held-out {held}: best val AP (15 seen subjects) {best:.4f}", flush=True)
        m = SwitchDetector().to(E.DEV)
        m.load_state_dict(torch.load(ck, map_location=E.DEV))
        m.eval()
        val, test = [listens[i] for i in va_idx], [listens[i] for i in te_idx]
        for ls, ix in ((val, va_idx), (test, te_idx)):
            p, u, a = E.sage_signals([m], ls, eeg[ix])
            E.attach(ls, p, u, a)
        for l in test:                                           # seen-subject ensemble on the same listens
            k = f"{l['subject']}_t{l['trial']}"
            l["seen_logit"] = np.log(np.clip(seen_p[k], 1e-5, 1 - 1e-5) / (1 - np.clip(seen_p[k], 1e-5, 1 - 1e-5)))
            l["seen_ear"] = seen_a[k]
        thr, refr = E.tune_threshold(val, "sage_logit")
        row = dict(fold=f, held_out=held, n_test=len(test),
                   unseen=dict(auc_0_3s=E.auc_after_switch(test, "sage_logit", 0, 3.0), ear_auc=ear_auc(test),
                               **E.event_metrics(test, "sage_logit", thr, refr)),
                   seen_ensemble=dict(auc_0_3s=E.auc_after_switch(test, "seen_logit", 0, 3.0), ear_auc=ear_auc(test, "seen_ear"),
                                      **E.event_metrics(test, "seen_logit", *E.tune_threshold(test, "seen_logit"))),   # threshold on test: favours the reference
                   node_v2_hazard_ref=dict(auc_0_3s=E.auc_after_switch(test, "node_haz", 0, 3.0)))
        for s in held:
            ls = [l for l in test if l["subject"] == s]
            res["per_subject"][s] = dict(unseen_switch_auc=E.auc_after_switch(ls, "sage_logit", 0, 3.0), unseen_ear_auc=ear_auc(ls))
        res["folds"].append(row)
        u = row["unseen"]
        print(f"fold {f} {held}: UNSEEN switch AUC {u['auc_0_3s']:.3f} F1 {u['f1']:.3f} ear AUC {u['ear_auc']:.3f} | "
              f"seen-ensemble AUC {row['seen_ensemble']['auc_0_3s']:.3f} ear {row['seen_ensemble']['ear_auc']:.3f}", flush=True)
    ps = res["per_subject"]
    res["summary"] = {k: dict(mean=float(np.mean([r["unseen"][k] for r in res["folds"]])),
                              seen_mean=float(np.mean([r["seen_ensemble"][k] for r in res["folds"]])))
                      for k in ("auc_0_3s", "f1", "ear_auc")}
    res["subject_ranges"] = {k: [float(min(v[k] for v in ps.values())), float(max(v[k] for v in ps.values()))]
                             for k in ("unseen_switch_auc", "unseen_ear_auc")}
    (C.OUT_DIR / "loso.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["summary"], indent=1), res["subject_ranges"])


if __name__ == "__main__":
    main()
