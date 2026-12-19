"""Evidence of the EEG encoder before Stage 1, for comparison (and SGAD's, as an outside reference).

    python evidence.py                  # NODE_V2 weights as trained, in eeg.py's copy, on the normalised audio
                                        #   -> cache/switch_tse/v2/evidence_node_pretrained.npz (~1 min); then
                                        #   python switch.py --run node_pretrained  fits the filter on it
    python evidence.py --source sgad    # SGAD FCTNet margin, out of fold (LOAO), reference only: a second encoder

For every listen (subject x EEG trial, all splits) on the decision grid (a step every 0.25 s from the end of the
first 2 s window after the 2 s warm-up), in the format switch.py reads:
    margin   matcher score(left talker) - score(right talker) over the last 2 s (clean, normalised streams)
    haz      mean EEG hazard logit h(t) over the last 0.25 s ("when", not "which talker")
    target   fraction of the last 0.25 s attended to the LEFT talker; valid = at least half of it labelled
    times    decision time in s from the trial start
The trained switching module writes the same file for itself (switching.py --export, evidence_<SWITCH_RUN>.npz).
src/NODE_V2 is not imported: eeg.py holds the adapted copy and loads NODE_V2's checkpoint.
"""
import argparse
import json
import sys

import numpy as np
import torch

import config as C
from eeg import decision_times


@torch.no_grad()
def export(name="node_pretrained", device="cuda"):
    from data import load_mel_norm
    from switching import build, run_listens
    net, store, listens = build(device)                         # NODE_V2's weights, filter untrained
    rows = run_listens(net, store, load_mel_norm(), listens, device)
    times, out = decision_times(), {}
    for l, r in zip(listens, rows):
        key = f"{l['subject']}_t{l['trial']}"
        out.update({f"{key}__margin": r["margin"], f"{key}__haz": r["haz"], f"{key}__target": r["target"],
                    f"{key}__valid": r["valid"], f"{key}__times": times})
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(C.CACHE_DIR / f"evidence_{name}.npz", **out)
    print(f"-> {C.CACHE_DIR / f'evidence_{name}.npz'}")


@torch.no_grad()
def export_sgad(prefix=C.SGAD_RUN):
    """SGAD's FCTNet margin delta for every listen, each from the LOAO fold that never saw its stimulus.

    delta = r(EEG, left Mel) - r(EEG, right Mel) over a 1 s window (sign flipped from SGAD's right - left), put on
    the NODE_V2 grid: the mean over the windows that END in (t - 0.25 s, t]; no window -> 0 and valid = False.
    Reference only: the system uses one EEG encoder (NODE_V2); this second encoder's margin shows what a stronger
    matcher would give the same switching module with clean streams (switch.py --evidence sgad). Not used in the loop.
    """
    sys.path.insert(0, str(C.SGAD_DIR))
    import sgad_config as cfg
    from evaluate_sgad import fold_evidence
    from sgad_data import build_streams, load_cache, n_folds
    sys.path.remove(str(C.SGAD_DIR))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win, step = int(round(cfg.WINDOW_SEC * cfg.FS)), max(1, int(round(cfg.STEP_SEC * cfg.FS)))
    meta, speech = load_cache(cfg.CACHE_DIR, cfg.SPEECH_FILE)
    streams = build_streams(meta, speech, cfg.SUBJECTS, win, step)
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    by_key = {}
    for l in listens:
        by_key.setdefault((l["subject"], l["trigger"]), []).append(l)
    grid = decision_times()
    out, n_bad = {}, 0
    for fold in range(n_folds("loao", cfg)):
        _, items = fold_evidence("fctnet", prefix, "loao", fold, win, streams, speech, device)
        for it in items["test"]:
            cands = by_key[(it["subj"], int(it["code"]))]
            l = cands[0] if len(cands) == 1 else next(c for c in cands if c["trial"] + 1 == it["trial"])
            lab = np.full(C.TRIAL_SAMPLES, -1)
            for a, b, side in l["segments"]:
                lab[a:b] = side
            mid = np.minimum(it["starts"] + win // 2, C.TRIAL_SAMPLES - 1)
            agree = np.mean(lab[mid] == it["y"])                 # the window labels must match this listen
            n_bad += agree < 0.95
            ends = (np.asarray(it["starts"]) + win) / cfg.FS
            k = np.searchsorted(ends, grid, side="right")        # windows ending <= t
            k0 = np.searchsorted(ends, grid - C.DEC_HOP_S, side="right")
            d = -np.asarray(it["delta"], np.float64)
            cs = np.concatenate([[0.0], np.cumsum(d)])
            cnt = k - k0
            key = f"{l['subject']}_t{l['trial']}"
            out[f"{key}__delta"] = np.where(cnt > 0, (cs[k] - cs[k0]) / np.maximum(cnt, 1), 0.0).astype(np.float32)
            out[f"{key}__delta_valid"] = cnt > 0
        print(f"  fold {fold}: {len(items['test'])} streams", flush=True)
    print(f"{len(out) // 2} listens with SGAD evidence; {n_bad} with label mismatches")
    dst = C.CACHE_DIR / f"evidence_sgad_{prefix}.npz"
    np.savez(dst, **out)
    print(f"-> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["node", "sgad"], default="node")
    ap.add_argument("--run", default=None, help="SGAD run prefix (sgad)")
    ap.add_argument("--device", default="cuda", help="device for NODE_V2 evidence export")
    a = ap.parse_args()
    if a.source == "node":
        export(device=a.device)
    else:
        export_sgad(a.run or C.SGAD_RUN)
