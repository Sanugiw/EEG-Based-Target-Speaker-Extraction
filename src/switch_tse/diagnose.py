"""Why the closed loop stays at chance: diagnose the matching evidence, the hazard and the closed-loop segments.

  $PY diagnose.py [--runs node_pretrained v2sw] [--loop test_loop.json]   -> results/switch_tse/<v>/diagnosis.json / .md

1. Matching evidence per 2 s window: AUC, accuracy and d' on train / val / test (generalisation gap).
2. Causal averaging of the margin over 2-20 s, scored only where the whole span is one attention state.
3. Per-subject test AUC, and the margin per stimulus set and attended stream (loudness bias left after normalisation).
4. Hazard: AUC of the 1.5 s after a true switch against the rest.
5. Attention alternates at almost every switch, so 'which talker' = start side x parity of the switches so far. The
   margin accumulated over the trial in that switch-aligned frame, (a) with the true switch times, (b) with switches
   detected from the hazard (threshold and refractory fitted on val).
6. Closed-loop segments: score by segment length, wrong-talker cost and the memory accuracy needed to beat the mixture.
"""
import argparse, json
import numpy as np
from sklearn.metrics import roc_auc_score

import config as C
import switch as S

BINS = [(4, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 61)]


def pure(l):
    return l["valid"] & ((l["target"] < 0.01) | (l["target"] > 0.99))


def window_stats(L, split):
    m = np.concatenate([l["margin"][pure(l)] for l in L if l["split"] == split])
    t = np.concatenate([l["target"][pure(l)] > 0.5 for l in L if l["split"] == split])
    d = (m[t].mean() - m[~t].mean()) / np.sqrt(0.5 * (m[t].var() + m[~t].var()))
    return dict(auc=roc_auc_score(t, m), acc=((m > 0) == t).mean(), dprime=d, n=len(m))


def integrated(L, split, span_s):
    K = int(round((span_s - C.DEC_WIN_S) / C.DEC_HOP_S)) + 1
    ms, ts = [], []
    for l in L:
        if l["split"] != split:
            continue
        cs, tgt, ok = np.concatenate([[0], np.cumsum(l["margin"])]), l["target"], pure(l)
        for i in range(K - 1, len(tgt)):
            seg = tgt[i - K + 1:i + 1]
            if ok[i - K + 1:i + 1].all() and seg.max() - seg.min() < 0.01:
                ms.append((cs[i + 1] - cs[i - K + 1]) / K); ts.append(tgt[i] > 0.5)
    ms, ts = np.asarray(ms), np.asarray(ts)
    return dict(auc=roc_auc_score(ts, ms), acc=((ms > 0) == ts).mean(), n=len(ms))


def true_parity(l):
    first, p = l["segments"][0][2], np.zeros(len(l["times"]))
    for a, b, side in l["segments"]:
        p[(l["times"] * C.EEG_FS > a) & (l["times"] * C.EEG_FS <= b)] = 1 if side == first else -1
    return p, first


def hazard_parity(l, tau, refr):
    p, s, last = np.ones(len(l["times"])), 1, -1e9
    for i, (t, h) in enumerate(zip(l["times"], l["haz"])):
        if h > tau and t - last > refr:
            s, last = -s, t
        p[i] = s
    return p


def parity_score(L, fn):
    """Causal: start side = sign of sum_j margin_j * parity_j (stream 0 = +); attended = start side x parity."""
    hits, tb = [], []
    for l in L:
        par = fn(l)
        start0 = np.cumsum(np.where(l["valid"], l["margin"] * par, 0.0)) > 0
        att0 = np.where(par > 0, start0, ~start0)
        hits.append((att0 == (l["target"] > 0.5))[pure(l)]); tb.append(l["times"][pure(l)])
    hits, tb = np.concatenate(hits), np.concatenate(tb)
    return dict(acc=hits.mean(), by_time=[hits[(tb >= a) & (tb < b)].mean() for a, b in BINS])


def evidence_report(run):
    L = S.load_evidence(S.load_listens(), run, evidence="node")
    test = [l for l in L if l["split"] == "test"]
    val = [l for l in L if l["split"] == "val"]
    r = {s: window_stats(L, s) for s in ("train", "val", "test")}
    r["integration"] = {f"{s}s": {sp: integrated(L, sp, s) for sp in ("val", "test")} for s in (2, 4, 6, 10, 20)}
    subj = {}
    for l in test:
        subj.setdefault(l["subject"], []).append(l)
    r["subjects"] = {k: window_stats(v, "test")["auc"] for k, v in sorted(subj.items(), key=lambda kv: int(kv[0][1:]))}
    grp = {}
    for l in test:
        ok, t = pure(l), l["target"] > 0.5
        mix = "mix001-030" if int(l["mix_file"].split("_")[1].split(".")[0]) <= 30 else "mix031-060"
        for side, sel in (("stream 0 attended", t), ("stream 1 attended", ~t)):
            grp.setdefault(f"{mix}, {side}", []).append(l["margin"][ok & sel])
    r["groups"] = {k: float((np.concatenate(v) > 0).mean()) for k, v in grp.items()}
    h = np.concatenate([l["haz"][l["valid"]] for l in test])
    y = []
    for l in test:
        sw, near = np.asarray([a for a, _, _ in l["segments"][1:]], float) / C.EEG_FS, np.zeros(len(l["times"]), bool)
        for s in sw:
            near |= (l["times"] >= s) & (l["times"] < s + 1.5)
        y.append(near[l["valid"]])
    r["hazard_auc"] = roc_auc_score(np.concatenate(y), h)
    r["parity_true"] = {sp: parity_score(ls, lambda l: true_parity(l)[0]) for sp, ls in (("val", val), ("test", test))}
    r["parity_true"]["whole_trial_test"] = float(np.mean(
        [(np.sum(np.where(l["valid"], l["margin"] * true_parity(l)[0], 0)) > 0) == (true_parity(l)[1] == 0) for l in test]))
    best = None
    for tau in np.quantile(np.concatenate([l["haz"] for l in val]), [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]):
        for refr in (2.0, 3.0, 4.0, 6.0, 8.0):
            a = parity_score(val, lambda l: hazard_parity(l, tau, refr))["acc"]
            if best is None or a > best[0]:
                best = (a, tau, refr)
    _, tau, refr = best
    r["parity_hazard"] = dict(parity_score(test, lambda l: hazard_parity(l, tau, refr)), tau=tau, refractory=refr,
                              switches_per_trial=float(np.mean([np.sum(np.diff(hazard_parity(l, tau, refr)) != 0) for l in test])))
    return r


def loop_report(path):
    d = json.load(open(path))
    g = lambda k: np.array([x[k] for x in d["segments"]], float)
    mix, dur, right = g("mix_si_sdr"), g("dur"), g("hard_si_sdr") > g("hard_other")
    r = dict(generator=d.get("generator"), steps=d.get("steps"), pf_power=d.get("pf_power"), hard_right=right.mean())
    for k in [k for k in ("hard", "hard_pf", "hard_rf") if f"{k}_si_sdr" in d["segments"][0]]:
        a, b = np.mean(g(f"{k}_si_sdr")[right] - mix[right]), np.mean(g(f"{k}_si_sdr")[~right] - mix[~right])
        r[k] = dict(right=a, wrong=b, break_even=b / (b - a))
    r["w_when_right"], r["w_when_wrong"] = g("mean_w")[right].mean(), g("mean_w")[~right].mean()
    r["by_duration"] = []
    for a, b in [(0, 4), (4, 8), (8, 12), (12, 20), (20, 61)]:
        m = (dur >= a) & (dur < b)
        r["by_duration"].append(dict(span=f"{a}-{b} s", n=int(m.sum()), oracle=np.mean(g("oracle_si_sdr")[m] - mix[m]),
                                     oracle_pf=np.mean(g("oracle_pf_si_sdr")[m] - mix[m]),
                                     **({"oracle_rf": np.mean(g("oracle_rf_si_sdr")[m] - mix[m])}
                                        if "oracle_rf_si_sdr" in d["segments"][0] else {})))
    return r


def markdown(res):
    out = ["## Diagnosis of the switching evidence (test listens unless noted)", ""]
    for run, r in res["evidence"].items():
        out += [f"### Evidence `{run}`", "",
                "| Split | AUC | Accuracy | d′ |", "|---|---|---|---|"]
        out += [f"| {s} | {r[s]['auc']:.3f} | {100 * r[s]['acc']:.1f} % | {r[s]['dprime']:.3f} |" for s in ("train", "val", "test")]
        out += ["", "Causal averaging (only where the whole span is one attention state): " + "; ".join(
            f"{k}: AUC {v['test']['auc']:.3f}, {100 * v['test']['acc']:.1f} %" for k, v in r["integration"].items()) + ".",
                "", f"Per-subject test AUC: mean {np.mean(list(r['subjects'].values())):.3f}, range "
                f"{min(r['subjects'].values()):.2f}-{max(r['subjects'].values()):.2f}. Hazard AUC: {r['hazard_auc']:.3f}.",
                "", "Fraction of windows with margin > 0: " + "; ".join(f"{k} {100 * v:.1f} %" for k, v in r["groups"].items()) + ".",
                "", f"Switch-aligned accumulation, true switch times: {100 * r['parity_true']['test']['acc']:.1f} % "
                f"(by time: {', '.join(f'{100 * x:.0f}' for x in r['parity_true']['test']['by_time'])} %); whole trial, "
                f"start side right in {100 * r['parity_true']['whole_trial_test']:.1f} % of listens. Hazard-detected switches: "
                f"{100 * r['parity_hazard']['acc']:.1f} % ({r['parity_hazard']['switches_per_trial']:.1f} detected per trial; "
                "true 5.1).", ""]
    for name, r in res.get("loop", {}).items():
        out += [f"### Closed loop `{name}` ({r['generator']}, {r['steps']} steps, mask power {r['pf_power']})", "",
                f"Hard output right talker in {100 * r['hard_right']:.1f} % of segments. SI-SDRi when right / wrong: hard "
                f"{r['hard']['right']:+.2f} / {r['hard']['wrong']:+.2f} dB (break-even memory accuracy "
                f"{100 * r['hard']['break_even']:.0f} %), with post-filter {r['hard_pf']['right']:+.2f} / {r['hard_pf']['wrong']:+.2f} dB "
                f"({100 * r['hard_pf']['break_even']:.0f} %). Mean guidance weight when right / wrong: {r['w_when_right']:.3f} / "
                f"{r['w_when_wrong']:.3f}.", "", "| Segment length | n | True memory SI-SDRi | + post-filter |", "|---|---|---|---|"]
        out += [f"| {b['span']} | {b['n']} | {b['oracle']:+.2f} dB | {b['oracle_pf']:+.2f} dB |" for b in r["by_duration"]]
        out += [""]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["node_pretrained", "v2sw"])
    ap.add_argument("--loop", nargs="*", default=["test_loop.json", "test_loop_refine_best.json"])
    a = ap.parse_args()
    res = {"evidence": {run: evidence_report(run) for run in a.runs},
           "loop": {p: loop_report(C.OUT_DIR / p) for p in a.loop if (C.OUT_DIR / p).exists()}}
    (C.OUT_DIR / "diagnosis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    md = markdown(res)
    (C.OUT_DIR / "diagnosis.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {C.OUT_DIR / 'diagnosis.md'} / .json")
