"""Comparison table: results/NODE_V2/comparison.md

    python results.py

A  time branch (stage 1), mean [min, max] over seeds: matching with windows of at least 2 s
B  switch branch + tracker (stage 2): gate, Sw-F1, latency, hazard AUROC, oracle TSE (2 s decisions)
C  fusion probe (stage 3): mono mixture + e(t) -> attended talker, vs the no-EEG probe and shuffled EEG
D  earlier encoders on the SAME split and test listens (Encoder_NODE runs and the linear model), at 2 s / 4 s
E  cross-subject left/right encoders (REVE, CBraMod, lateral_gat): different task and split, reference only
Model selection is on validation; test numbers are only reported. A difference smaller than the seed range is noise.
"""
import json
import re

import numpy as np

import config as C


def load(directory, split):
    out = {}
    for p in sorted(directory.glob(f"{split}_*/summary.json")):
        run = p.parent.name[len(split) + 1:]
        if not run.startswith("smoke"):
            out[run] = json.loads(p.read_text())
    return out


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return float("nan")
        d = d[k]
    return d


def grouped(title, pattern, cols, val, test, note=""):
    runs = sorted(r for r in test if re.match(pattern, r))
    if not runs:
        return [f"## {title}", "", "(no finished runs yet)", ""]
    rows = {r: [f(val.get(r, {}), test[r]) for _, f in cols] for r in runs}
    groups = {}
    for r in runs:
        groups.setdefault(re.sub(r"_s\d+", "", r), []).append(rows[r])
    head = "| " + " | ".join(["variant"] + [c for c, _ in cols]) + " |"
    lines = [f"## {title}", ""] + ([note, ""] if note else []) + [head, "|" + "---|" * (len(cols) + 1)]
    for g, rs in sorted(groups.items(), key=lambda kv: -np.nanmean([x[0] for x in kv[1]])):
        a = np.array(rs, float)
        cells = []
        for j, (c, _) in enumerate(cols):
            m = np.nanmean(a[:, j]) if np.isfinite(a[:, j]).any() else float("nan")
            fmt = (lambda x: f"{x:.2f}") if ("dB" in c or "s)" in c or "AUROC" in c) else pct
            cells.append(fmt(m) + (f" [{fmt(np.nanmin(a[:, j]))}, {fmt(np.nanmax(a[:, j]))}]"
                                   if len(a) > 1 and np.isfinite(a[:, j]).all() else ""))
        lines.append(f"| {g} (n={len(a)}) | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    val, test = load(C.OUT_DIR, "val"), load(C.OUT_DIR, "test")
    lines = ["# NODE_V2 vs other encoders (windows >= 2 s)", "",
             "Same StimList split and test listens (144) as Encoder_NODE. Balanced = mean of attend-left and "
             "attend-right; attend-right is the honest number (the left talker is louder in 49/60 stimuli). "
             "Brackets: [min, max] over seeds.", ""]

    A = [("val match 2 s", lambda v, t: get(v, "normal", "match_2.0s", "balanced")),
         ("test match 2 s", lambda v, t: get(t, "normal", "match_2.0s", "balanced")),
         ("test 2 s right", lambda v, t: get(t, "normal", "match_2.0s", "right")),
         ("test match 4 s", lambda v, t: get(t, "normal", "match_4.0s", "balanced")),
         ("test match 8 s", lambda v, t: get(t, "normal", "match_8.0s", "balanced")),
         ("mismatch 2 s", lambda v, t: get(t, "normal", "mismatch_2s", "balanced")),
         ("mirror 2 s", lambda v, t: get(t, "mirror", "match_2.0s", "balanced")),
         ("shuffle 2 s", lambda v, t: get(t, "shuffle", "match_2.0s", "balanced"))]
    lines += grouped("A. Time branch (stage 1: EEG-speech matching)", r"^(attn_nopos|attn|conv)_s\d+$", A, val, test,
                     "conv = Encoder_NODE's front-end + GRU retrained under the 2 s protocol (the baseline); attn = "
                     "electrode tokens + REVE/CBraMod position encoding + spatial attention; attn_nopos = attn without "
                     "position terms (electrodes then differ only through the subject adapter).")
    B = [("val gate", lambda v, t: get(v, "normal", "gate_tracker", "balanced")),
         ("test gate", lambda v, t: get(t, "normal", "gate_tracker", "balanced")),
         ("test gate right", lambda v, t: get(t, "normal", "gate_tracker", "right")),
         ("Sw-F1", lambda v, t: get(t, "normal", "gate_tracker", "switch_f1")),
         ("latency (s)", lambda v, t: get(t, "normal", "gate_tracker", "switch_latency_s")),
         ("hazard AUROC", lambda v, t: get(t, "normal", "hazard_auroc")),
         ("hazard AUROC mirror", lambda v, t: get(t, "mirror", "hazard_auroc")),
         ("oracle SI-SDRi dB", lambda v, t: get(t, "normal", "oracle_tse", "tracker", "si_sdri")),
         ("2 s window gate", lambda v, t: get(t, "normal", "gate_window", "balanced"))]
    lines += grouped("B. Switch branch + tracker (stage 2, decisions every 0.25 s from 2 s windows)",
                     r"^(attn_nopos|attn|conv)_s\d+_(spec|fs)$", B, val, test,
                     "spec = spectral (lateralization-change) branch; fs = Encoder_NODE's slow GRU on the fast state. "
                     "Oracle SI-SDRi: gate applied to the clean streams; always-left gives about -0.1 dB.")
    P = [("val probe", lambda v, t: get(v, "normal", "probe", "balanced")),
         ("test probe", lambda v, t: get(t, "normal", "probe", "balanced")),
         ("attend-left", lambda v, t: get(t, "normal", "probe", "left")),
         ("attend-right", lambda v, t: get(t, "normal", "probe", "right")),
         ("shuffled EEG", lambda v, t: get(t, "shuffle", "probe", "balanced")),
         ("mirrored EEG", lambda v, t: get(t, "mirror", "probe", "balanced")),
         ("MSE gain vs mixture (x100)", lambda v, t: get(t, "normal", "probe", "mse_gain_vs_mixture"))]
    lines += grouped("C. Fusion probe (stage 3: mono mixture log-Mel attends to the last 2 s of e(t))",
                     r"^(.+_s\d+_(spec|fs)|noeeg_s\d+)_probe$", P, val, test,
                     "Accuracy = the probe's output is closer to the attended than to the unattended talker (2 s "
                     "windows). noeeg = the same probe without EEG: what the priors alone give.")

    S = [("val gate", lambda v, t: get(v, "normal", "gate_tracker", "balanced")),
         ("test gate", lambda v, t: get(t, "normal", "gate_tracker", "balanced")),
         ("attend-left", lambda v, t: get(t, "normal", "gate_tracker", "left")),
         ("attend-right", lambda v, t: get(t, "normal", "gate_tracker", "right")),
         ("far from key presses", lambda v, t: get(t, "normal", "gate_tracker_far", "balanced")),
         ("no frontal electrodes", lambda v, t: get(t, "nofrontal", "gate_tracker", "balanced")),
         ("mirrored EEG", lambda v, t: get(t, "mirror", "gate_tracker", "balanced")),
         ("ear head 2 s", lambda v, t: get(t, "normal", "ear_2.0s", "balanced")),
         ("ear head 4 s", lambda v, t: get(t, "normal", "ear_4.0s", "balanced")),
         ("ear head 2 s, mirrored", lambda v, t: get(t, "mirror", "ear_2.0s", "balanced")),
         ("Sw-F1", lambda v, t: get(t, "normal", "gate_tracker", "switch_f1")),
         ("latency (s)", lambda v, t: get(t, "normal", "gate_tracker", "switch_latency_s")),
         ("oracle SI-SDRi dB", lambda v, t: get(t, "normal", "oracle_tse", "tracker", "si_sdri"))]
    lines += grouped("F. Side-blind vs side-aware encoder (conv time branch, fs switch, stage 2)",
                     r"^(conv|convside)_s\d+_fs$", S, val, test,
                     "convside = no mirror / stream-swap augmentation + an attended-ear head on signed band-power "
                     "lateralization and the fast state; the tracker adds its evidence to the matching margin. A side-"
                     "aware model that really uses the hemispheres should DROP on mirrored EEG; a drop far from key "
                     "presses or without frontal electrodes points to motor or eye-movement signals.")

    # ---------------- D. earlier encoders, same split
    bv, bt = load(C.BASELINE_DIR, "val"), load(C.BASELINE_DIR, "test")
    lines += ["## D. Earlier encoders on the same split and test listens", "",
              "Encoder_NODE runs were trained with 1/2/4 s windows and 1 s tracker decisions; their matching is "
              "re-read at 2 s / 4 s here, and their gate uses 1 s decisions (not directly comparable to table B).", "",
              "| encoder | test match 2 s | 2 s right | test match 4 s | mirror 2 s | shuffle 2 s | gate (1 s decisions) |",
              "|---|---|---|---|---|---|---|"]
    groups = {}
    for r, t in bt.items():
        if "normal" not in t:
            continue
        key = re.sub(r"_s\d+$", "", r)
        groups.setdefault(key, []).append(t)
    for key in sorted(groups, key=lambda k: -np.mean([get(t, "normal", "match_2.0s", "balanced") for t in groups[k]])):
        ts = groups[key]
        f = lambda *k: np.nanmean([get(t, *k) for t in ts])
        lines.append(f"| Encoder_NODE {key} (n={len(ts)}) | {pct(f('normal', 'match_2.0s', 'balanced'))} | "
                     f"{pct(f('normal', 'match_2.0s', 'right'))} | {pct(f('normal', 'match_4.0s', 'balanced'))} | "
                     f"{pct(f('mirror', 'match_2.0s', 'balanced'))} | {pct(f('shuffle', 'match_2.0s', 'balanced'))} | "
                     f"{pct(f('normal', 'gate_tracker', 'balanced')) if ts[0].get('stage', 1) >= 2 else '-'} |")
    lp = C.BASELINE_DIR / "linear" / "summary.json"
    if lp.exists():
        lin = json.loads(lp.read_text())
        band, mode = lin["best"]
        c = lin["configs"][band][mode]
        lines.append(f"| linear backward model ({band} Hz, {mode}) | {pct(get(c, 'test', 'match_2.0s', 'balanced'))} | "
                     f"{pct(get(c, 'test', 'match_2.0s', 'right'))} | {pct(get(c, 'test', 'match_4.0s', 'balanced'))} | "
                     f"{pct(get(c, 'test_mirror', 'match_2.0s', 'balanced'))} | "
                     f"{pct(get(c, 'test_shuffle', 'match_2.0s', 'balanced'))} | - |")
    lines.append("")

    # ---------------- E. cross-subject left/right encoders
    lines += ["## E. Cross-subject left/right encoders (different task and split: reference only)", "",
              "Leave-one-subject-out, all 18 subjects, label = attended ear (not which talker), balanced accuracy. "
              "Not comparable with A-D: other split, unseen subjects, and an ear label that loudness can confound.", "",
              "| encoder | window | fine-tuned / trained | frozen probe | band power |", "|---|---|---|---|---|"]
    for name, path, w in (("REVE (LoRA)", "Encoder/reve_finetune_loso_1s_all", "1 s"),
                          ("REVE (LoRA)", "Encoder/reve_finetune_loso_2s_all", "2 s"),
                          ("CBraMod", "cbramod/finetune_loso_4s_all", "4 s")):
        p = C.ROOT / "results" / path / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            lines.append(f"| {name} | {w} | {pct(get(s, 'finetuned_test_bal_acc', 'mean'))} | "
                         f"{pct(get(s, 'frozen_probe', 'mean'))} | {pct(get(s, 'bandpower', 'mean'))} |")
    p = C.ROOT / "results" / "lateral_gat" / "full_2s" / "summary.json"
    if p.exists():
        s = json.loads(p.read_text())
        acc = s["test_bal_acc"]
        acc = acc.get("mean", np.nan) if isinstance(acc, dict) else acc
        bp = s["bandpower"]
        bp = bp.get("mean", np.nan) if isinstance(bp, dict) else bp
        lines.append(f"| lateral_gat | 2 s | {pct(acc)} | - | {pct(bp)} |")
    text = "\n".join(lines) + "\n"
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / "comparison.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
