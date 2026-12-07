"""Collect results/Encoder_NODE/{val,test}_<run>/summary.json into results/Encoder_NODE/summary.md.

The best run is chosen on VALIDATION balanced gate accuracy (tracker); test numbers are only reported.
    python results.py
    python results.py --sweep sp_      # stage-1 table of run_speech_sweep.sh -> results/Encoder_NODE/sweep_sp.md
    python results.py --sweep arch_    # stage-1 table of run_arch_sweep.sh   -> results/Encoder_NODE/sweep_arch.md
"""
import json

import numpy as np

import config as C


def load(split):
    out = {}
    for p in sorted(C.OUT_DIR.glob(f"{split}_*/summary.json")):
        run = p.parent.name[len(split) + 1:]
        if run.startswith("smoke"):
            continue
        with open(p) as f:
            out[run] = json.load(f)
    return out


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def sweep_table(prefix):
    """Stage-1 comparison of runs named <prefix><variant>_s<seed> (run_speech_sweep.sh): one row per run, then the
    mean over seeds per variant with the seed range. Matching metrics only (the tracker is untrained in stage 1)."""
    val, test = load("val"), load("test")
    runs = sorted(r for r in set(val) & set(test) if r.startswith(prefix))
    if not runs:
        print(f"no finished {prefix}* runs yet")
        return
    cols = [("val match 1 s", lambda v, t: v["normal"]["match_1.0s"]["balanced"]),
            ("val mismatch 1 s", lambda v, t: v["normal"]["mismatch_1s"]["balanced"]),
            ("test match 1 s", lambda v, t: t["normal"]["match_1.0s"]["balanced"]),
            ("test match 1 s right", lambda v, t: t["normal"]["match_1.0s"]["right"]),
            ("test match 4 s", lambda v, t: t["normal"]["match_4.0s"]["balanced"]),
            ("test mismatch 1 s", lambda v, t: t["normal"]["mismatch_1s"]["balanced"]),
            ("shuffle 1 s", lambda v, t: t["shuffle"]["match_1.0s"]["balanced"])]
    rows = {r: [f(val[r], test[r]) for _, f in cols] for r in runs}
    head = "| " + " | ".join(["run"] + [c for c, _ in cols]) + " |"
    lines = [f"# Stage-1 sweep: {prefix}*", "", "Per run:", "", head, "|" + "---|" * (len(cols) + 1)]
    lines += [f"| {r} | " + " | ".join(pct(x) for x in rows[r]) + " |" for r in runs]
    groups = {}
    for r in runs:
        groups.setdefault(r[len(prefix):].rsplit("_s", 1)[0], []).append(rows[r])
    lines += ["", "Mean over seeds [min, max] (a difference smaller than the seed range is noise):", "", head,
              "|" + "---|" * (len(cols) + 1)]
    for g, rs in sorted(groups.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
        a = np.array(rs)
        cells = [f"{pct(a[:, j].mean())}" + (f" [{pct(a[:, j].min())}, {pct(a[:, j].max())}]" if len(a) > 1 else "")
                 for j in range(len(cols))]
        lines.append(f"| {g} (n={len(a)}) | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (C.OUT_DIR / f"sweep_{prefix.rstrip('_')}.md").write_text(text)
    print(text)


def main():
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--sweep":
        return sweep_table(sys.argv[2])
    val, test = load("val"), load("test")
    runs = sorted(r for r in set(val) | set(test) if not r.startswith(("sp_", "arch_")))     # sweeps have their own table
    if not runs:
        print("no results yet")
        return
    best = max((r for r in runs if r in val), key=lambda r: val[r]["normal"]["gate_tracker"]["balanced"], default=None)
    head = ("| run | stage | val gate | val match 1 s | test match 1 s (bal / right) | test match 4 s | "
            "test gate (bal / right) | Sw-F1 | latency s | oracle SI-SDRi dB | mirror 1 s | shuffle 1 s |")
    lines = ["# Encoder_NODE results", "", f"Best on validation: **{best}**", "", head, "|" + "---|" * 12]
    for r in runs:
        v, t = val.get(r, {}).get("normal", {}), test.get(r, {})
        tn = t.get("normal", {})
        m1, m4, g = tn.get("match_1.0s", {}), tn.get("match_4.0s", {}), tn.get("gate_tracker", {})
        o = tn.get("oracle_tse", {}).get("tracker", {})
        lines.append(
            f"| {r}{' ★' if r == best else ''} | {t.get('stage', val.get(r, {}).get('stage', '-'))} "
            f"| {pct(v.get('gate_tracker', {}).get('balanced'))} | {pct(v.get('match_1.0s', {}).get('balanced'))} "
            f"| {pct(m1.get('balanced'))} / {pct(m1.get('right'))} | {pct(m4.get('balanced'))} "
            f"| {pct(g.get('balanced'))} / {pct(g.get('right'))} | {pct(g.get('switch_f1'))} "
            f"| {g.get('switch_latency_s', float('nan')):.2f} | {o.get('si_sdri', float('nan')):.2f} "
            f"| {pct(t.get('mirror', {}).get('match_1.0s', {}).get('balanced'))} "
            f"| {pct(t.get('shuffle', {}).get('match_1.0s', {}).get('balanced'))} |")
    text = "\n".join(lines) + "\n"
    (C.OUT_DIR / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
