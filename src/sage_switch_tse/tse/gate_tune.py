"""Step 3: tune the output gate on REAL closed-loop streams (validation), report once on test.

The closed loop (val_loop.py) saved, per listen, the extracted stream, the refined stream and the filter's P(other) at every 0.25 s
step. The gate only mixes mixture and stream after the fact, so its settings can be swept offline with the real extractor:
    w = (2 sigmoid(alpha / tau) - 1)_+ ** gamma,  alpha = log((1 - P_other) / P_other),  tau = tau0 + lam p_sw + mu u
(SAGE-style), the original switch_tse gate (1 - 2 P_other)_+ ** gamma, and a constant weight (no EEG at all) as a reference.
Commit decisions (theta, refractory) were made inside the loop and stay as they were.
    python gate_tune.py  -> ../results/closed_loop/gate_tuned.md / .json
"""
import itertools
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
import config as C
import evaluate as E
import switch as S

HERE = C.HERE
CAP = C.SI_SDR_CAP


def load(split, suffix=""):
    z = dict(np.load(C.CACHE_DIR / f"loop_{split}.npz"))                  # read each array ONCE (NpzFile re-reads on every access)
    rf_all = np.load(C.CACHE_DIR / f"loop_{split}{suffix}.npz")["rf"] if suffix else z["rf"]      # suffix '_ft': fine-tuned refiner
    sig = dict(np.load(HERE / "cache" / "signals_final.npz"))
    idx = {k: i for i, k in enumerate(sig["keys"])}
    ls = {f"{l['subject']}_t{l['trial']}": l for l in S.load_evidence(S.load_listens(), "node_pretrained", "node")}
    rows = []
    for i, k in enumerate(z["keys"]):
        l = ls[k]
        n = z["s"].shape[1]
        segs = []
        x = S.audio8k(l["mix_file"])
        s8, r8 = E.to8k(z["s"][i].astype(np.float32)), E.to8k(rf_all[i].astype(np.float32))
        for a, b, side in S.segments_of(l):
            tt = np.arange(a, b) / C.METRIC_SR
            kk = np.clip(np.searchsorted(l["times"], tt, side="right") - 1, 0, len(l["times"]) - 1)
            xm, ref = x[0, a:b] + x[1, a:b], x[side, a:b]
            segs.append((kk, xm, ref, s8[a:b], r8[a:b], E.sdr8(xm, ref)))
        j = idx[k]
        p = np.clip(sig["p"][j], 1e-5, 1 - 1e-5)
        rows.append(dict(po=z["po"][i], p=p, u=sig["u"][j], segs=segs))
    return rows


def weights(r, kind, **g):
    po = np.clip(np.nan_to_num(r["po"], nan=0.5), 1e-4, 1 - 1e-4)
    if kind == "const":
        return np.full_like(po, g["c"])
    if kind == "switch_tse":
        return np.clip(1 - 2 * po, 0, 1) ** g["gamma"]
    tau = g["tau0"] + g["lam"] * r["p"] + g["mu"] * r["u"]
    return np.clip(2 / (1 + np.exp(-np.log((1 - po) / po) / tau)) - 1, 0, None) ** g["gamma"]


def score(rows, kind, **g):
    """-> SI-SDRi (dB) of the gated stream and of the gated refined stream (clipped as in switch_tse's summary)."""
    out = {"s": [], "rf": [], "mix": []}
    for r in rows:
        w = weights(r, kind, **g)
        for kk, xm, ref, s, rf, ms in r["segs"]:
            out["s"].append(E.sdr8((1 - w[kk]) * xm + w[kk] * s, ref))
            out["rf"].append(E.sdr8((1 - w[kk]) * xm + w[kk] * rf, ref))
            out["mix"].append(ms)
    mix = np.clip(out["mix"], -CAP, CAP)
    return {k: float((np.clip(out[k], -CAP, CAP) - mix).mean()) for k in ("s", "rf")}


def grids():
    for tau0, lam, mu, gam in itertools.product((0.5, 1.0, 2.0), (0.0, 2.0, 5.0), (0.0, 5.0, 20.0), (0.5, 1.0, 2.0, 4.0)):
        yield "sage", dict(tau0=tau0, lam=lam, mu=mu, gamma=gam)
    for gam in (0.25, 0.5, 1.0, 2.0, 4.0):
        yield "switch_tse", dict(gamma=gam)
    for c in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        yield "const", dict(c=c)


def run(tag, suffix, outs):
    val, test = load("val", suffix), load("test", suffix)
    table = [(kind, g, score(val, kind, **g)) for kind, g in grids()]
    ref0 = score(test, "switch_tse", gamma=0.5)                  # the gate used in the first closed-loop run
    sel = {}
    for out in outs:
        for kind in ("sage", "switch_tse", "const"):
            kb = max((t for t in table if t[0] == kind), key=lambda t: t[2][out])
            sel[f"{out}/{kind}"] = dict(params=kb[1], val=kb[2][out], test=score(test, kind, **kb[1])[out])
    return dict(tag=tag, baseline_gate_test=ref0, selected=sel, val_grid=[dict(kind=k, params=g, **s) for k, g, s in table])


def main():
    results = [run("original refiner", "", ("s", "rf"))]
    if (C.CACHE_DIR / "loop_test_ft.npz").exists():
        results.append(run("fine-tuned refiner (wrong-memory training)", "_ft", ("rf",)))
    lines = ["## Gate tuned on real closed-loop validation streams, reported on test (SI-SDRi vs the mixture, dB)", "",
             "Closed-loop commit decisions are unchanged; only the output gate (and, for the second block, the refiner) differ.", ""]
    for r in results:
        b = r["baseline_gate_test"]
        lines += [f"### {r['tag']}", "", f"With the original switch_tse gate (gamma 0.5): stream {b['s']:+.2f}, refined stream {b['rf']:+.2f}.", "",
                  "| Output | Gate | Val | **Test** | Settings |", "|---|---|---|---|---|"]
        for k, v in r["selected"].items():
            out, kind = k.split("/")
            lines.append(f"| {'stream' if out == 's' else 'stream + refiner'} | {kind} | {v['val']:+.2f} | **{v['test']:+.2f}** | {v['params']} |")
        lines.append("")
    text = "\n".join(lines)
    (HERE / "results" / "closed_loop" / "gate_tuned.md").write_text(text + "\n")
    (HERE / "results" / "closed_loop" / "gate_tuned.json").write_text(json.dumps(results, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
