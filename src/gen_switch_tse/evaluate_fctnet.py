"""Evaluate NeuroDAC-Flow with SGAD's FCTNet + causal HSMM attention decoder.

This is deliberately separate from evaluate.py: the expensive acoustic loop is reused from loop_streams.npz,
so brain-decoder experiments run on the CPU in seconds.  The tracker threshold/refractory are selected only on
the 144 validation listens; gamma is then selected on validation clean-source playback.  Test labels are used only
for final metrics.  Generated slots are mapped from physical side using AASD's left_gender metadata and the
extractor's stable ordering (slot 0 male, slot 1 female), never from test attention labels or clean reference audio.

    cd src/gen_switch_tse
    ../../.venv/bin/python evaluate_fctnet.py
"""
import argparse
import json

import numpy as np

import brain as Bn
import config as C
from evaluate import score_listens, slot_map, summary, to8k


def run_tracker(listens, probs, hp):
    tracks = [Bn.track_side(p, l["times"], hp["theta"], hp["refractory_s"], hp.get("gamma", 0.0))
              for l, p in zip(listens, probs)]
    return np.stack([x[0] for x in tracks]), np.stack([x[1] for x in tracks]), np.stack([x[2] for x in tracks])


def clean_gate_score(listens, sides, p_other, gamma):
    """Validation SI-SDR(i) with perfect clean sources; mirrors switch_tse's confidence-gate selection."""
    vals, mixes = [], []
    for i, l in enumerate(listens):
        x = Bn.audio8k(l["mix_file"])
        for a, b, target in Bn.segments_of(l):
            t = np.arange(a, b) / C.METRIC_SR
            k = np.clip(np.searchsorted(l["times"], t, side="right") - 1, 0, len(l["times"]) - 1)
            side = sides[i, k]
            w = Bn.guidance(p_other[i, k], gamma)
            mix = x[0, a:b] + x[1, a:b]
            chosen = np.where(side == 0, x[0, a:b], x[1, a:b])
            est = w * chosen + (1 - w) * mix
            from evaluate import sdr8
            vals.append(sdr8(est, x[target, a:b]))
            mixes.append(sdr8(mix, x[target, a:b]))
    vals = np.clip(vals, -C.SI_SDR_CAP, C.SI_SDR_CAP)
    mixes = np.clip(mixes, -C.SI_SDR_CAP, C.SI_SDR_CAP)
    return {"si_sdr": float(np.mean(vals)), "si_sdri": float(np.mean(vals - mixes)), "n": len(vals)}


def calibrate(val, probs):
    """Select hysteresis by validation balanced accuracy, then the audio gate by validation SI-SDR."""
    candidates = []
    for theta in C.FCT_THETA_GRID:
        for refractory in C.FCT_REFRACTORY_GRID_S:
            hp = {"theta": theta, "refractory_s": refractory, "gamma": 0.0}
            sides, _, p_other = run_tracker(val, probs, hp)
            d = Bn.decision_metrics(val, sides)
            candidates.append((d["acc"], d["sw_f1"], -d["false_per_trial"], hp, sides, p_other, d))
    _, _, _, hp, sides, p_other, d = max(candidates, key=lambda x: x[:3])
    # Exact waveform scoring is substantially more expensive than posterior tracking.  Use one deterministic
    # validation listen per subject for gamma (all 18 subjects), while theta/refractory above use all 144 listens.
    gate_idx, seen = [], set()
    for i, l in enumerate(val):
        if l["subject"] not in seen:
            gate_idx.append(i)
            seen.add(l["subject"])
    gate_val = [val[i] for i in gate_idx]
    gated = [(clean_gate_score(gate_val, sides[gate_idx], p_other[gate_idx], gamma), gamma)
             for gamma in C.FCT_GAMMA_GRID]
    gate_score, gamma = max(gated, key=lambda x: x[0]["si_sdr"])
    hp = dict(hp, gamma=gamma)
    return hp, d, gate_score


def native_window_accuracy(decoder, listens):
    good = total = 0
    for l in listens:
        key = decoder.key(l)
        pred, y = decoder.data[f"{key}__pred"], decoder.data[f"{key}__y"]
        good += int((pred == y).sum())
        total += len(y)
    return good / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default=str(C.SGAD_DECISIONS))
    ap.add_argument("--test_decisions", default=None,
                    help="optional generated-voice FCTNet decisions; --decisions is still used for validation")
    ap.add_argument("--streams", default=str(C.OUT_DIR / "loop_streams.npz"))
    ap.add_argument("--out", default=str(C.OUT_DIR / "test_loop_fctnet"))
    args = ap.parse_args()

    listens = Bn.load_listens()
    val = [l for l in listens if l["split"] == "val"]
    test = [l for l in listens if l["split"] == "test"]
    decoder = Bn.FCTNetDecisions(args.decisions)
    test_decoder = Bn.FCTNetDecisions(args.test_decisions) if args.test_decisions else decoder

    val_probs = decoder.batch(val)
    hp, val_metrics, val_gate = calibrate(val, val_probs)
    print(f"calibration: {hp}; val acc {100 * val_metrics['acc']:.2f}%, "
          f"Sw-F1 {val_metrics['sw_f1']:.3f}, gated SI-SDRi {val_gate['si_sdri']:+.2f} dB", flush=True)

    z = np.load(args.streams)
    stims = sorted({l["mix_file"] for l in test})
    voices = {k: {m: z[f"{k}__{m}"].astype(np.float32) for m in stims} for k in ("gen", "clean")}
    stats = json.loads(str(z["stats"]))
    maps, consist = {}, {}
    for m in stims:
        maps[m], consist[m] = slot_map(voices["clean"][m], m)
    stats["slot_consistency"] = float(np.mean(list(consist.values())))
    voices8 = {k: {m: to8k(v) for m, v in d.items()} for k, d in voices.items()}

    probs = test_decoder.batch(test)
    side, w, _ = run_tracker(test, probs, hp)
    slots = Bn.sides_to_slots(test, side)
    _, w_prior, _ = run_tracker(test, probs, dict(hp, gamma=C.FCT_PRIOR_GAMMA))

    # Control: a different stimulus from the same subject.  This shuffles the complete FCTNet decision stream;
    # it is intentionally named a decision-stream control, not a re-run of FCTNet with mismatched EEG/audio.
    donors = []
    for l in test:
        own = [d for d in test if d["subject"] == l["subject"] and d["mix_file"] != l["mix_file"]]
        donors.append(own[0] if own else next(d for d in test if d["mix_file"] != l["mix_file"]))
    p_shuf = test_decoder.batch(test, donors)
    side_s, w_s, _ = run_tracker(test, p_shuf, hp)
    slots_s = Bn.sides_to_slots(test, side_s)
    dec = {"fctnet": (slots, w), "fctnet_prior": (slots, w_prior), "shuffled": (slots_s, w_s)}

    outputs = [("fctnet_hard", "fctnet", "clean", False),
               ("fctnet_gated", "fctnet", "clean", True),
               ("fctnet_gated_prior", "fctnet_prior", "clean", True),
               ("true_attention", "true", "clean", False),
               ("shuffled_gated", "shuffled", "clean", True)]
    rows = score_listens(test, voices8, maps, dec, outputs)
    keys = [x[0] for x in outputs]
    res = summary(rows, keys)
    talker = lambda l, p: maps[l["mix_file"]][p]
    res["decisions"] = Bn.decision_metrics(test, [talker(l, slots[i]) for i, l in enumerate(test)])
    res["decisions_shuffled"] = Bn.decision_metrics(test, [talker(l, slots_s[i]) for i, l in enumerate(test)])
    res["native_window_accuracy"] = native_window_accuracy(test_decoder, test)
    res["mean_w"] = float(w.mean())
    res["mean_w_prior"] = float(w_prior.mean())
    expected_maps = {l["mix_file"]: np.array([0, 1]) if l["left_gender"] == "male" else np.array([1, 0])
                     for l in test}
    res["metadata_slot_map_accuracy"] = float(np.mean([np.array_equal(maps[m], expected_maps[m]) for m in stims]))
    res.update(params=hp, validation_decisions=val_metrics, validation_gate=val_gate, acoustic=stats,
               validation_source=str(decoder.path), test_source=str(test_decoder.path),
               n_listens=len(test), n_stimuli=len(stims), segments=rows)

    names = {"fctnet_hard": "FCTNet + HSMM, hard", "fctnet_gated": "FCTNet + HSMM, gated",
             "fctnet_gated_prior": f"FCTNet + HSMM, fixed prior gate (gamma={C.FCT_PRIOR_GAMMA})",
             "true_attention": "True attention (upper bound)",
             "shuffled_gated": "Shuffled FCTNet decisions, gated"}
    d, ds, mx = res["decisions"], res["decisions_shuffled"], res["mixture"]
    lines = ["## NeuroDAC-Flow with SGAD FCTNet + causal HSMM (test)", "",
             f"{len(test)} listens, {len(stims)} unseen stimuli, {len(rows)} attention segments. Mixture SI-SDR "
             f"{mx['si_sdr']:+.2f} dB, STOI {mx['stoi']:.3f}.", "",
             f"Tracker parameters selected on validation only: theta {hp['theta']}, refractory "
             f"{hp['refractory_s']} s, gamma {hp['gamma']}. Native FCTNet/HSMM test-window accuracy: "
             f"{100 * res['native_window_accuracy']:.1f}%.", "",
             "| Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | Correct talker |", "|---|---|---|---|---|"]
    for k in keys:
        v = res[k]
        acc = f"{100 * v['acc']:.1f} %" if "acc" in v else "-"
        lines.append(f"| {names[k]} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | {acc} |")
    lines += ["", f"Tracked attended talker: {100 * d['acc']:.1f}% (left {100 * d['acc_left']:.1f}%, right "
              f"{100 * d['acc_right']:.1f}%), Sw-F1 {d['sw_f1']:.3f}, {d['switches_per_trial']:.1f} switches/trial "
              f"(true {d['true_per_trial']:.1f}); mean gate w {res['mean_w']:.2f}.",
              f"The fixed prior gate uses gamma {C.FCT_PRIOR_GAMMA} (set before this test) and has mean w "
              f"{res['mean_w_prior']:.2f}.",
              f"Shuffled-decision control: {100 * ds['acc']:.1f}% accuracy, Sw-F1 {ds['sw_f1']:.3f}. "
              f"Metadata side-to-slot map agreed with the reference-derived map on "
              f"{100 * res['metadata_slot_map_accuracy']:.1f}% of test stimuli."]
    text = "\n".join(lines)
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(args.out + ".md", "w") as f:
        f.write(text + "\n")
    print("\n" + text + f"\n-> {args.out}.md / .json", flush=True)


if __name__ == "__main__":
    main()
