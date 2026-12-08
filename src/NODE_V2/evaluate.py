"""Evaluate NODE_V2 on whole 60 s trials (after the 2 s warm-up). No TSE pipeline: clean talker streams stand
in for a perfect separator, and the fusion probe tests the encoder against the single-channel mixture.

    python evaluate.py --run attn_s0 --split test                 # latest stage of that run
    python evaluate.py --run attn_s0_spec --split val --no_audio
    python evaluate.py --run attn_s0 --max_listens 12 --no_audio  # quick check

Metrics (windows of at least 2 s; "balanced" = mean of attend-left and attend-right; attend-right is the
honest one because the left talker is louder in most stimuli):
  match_<w>s    attended talker's matching score > unattended talker's, non-overlapping w-s windows, purity >= 0.8
  mismatch_2s   attended talker now vs the same talker 20 s away (does e(t) track speech at all?)
  gate_tracker  decision every 0.25 s from the 2 s margin + slow state (stage >= 2); gate_window: sign of the 2 s margin.
                Sw-F1 / latency as in SGAD (a predicted switch to the right side within 5 s after a key press)
  hazard_auroc  h(t) from the EEG alone: frames within 1 s of a switch vs frames > 5 s from any switch
  probe         fusion probe (stage 3): its output is closer (MSE, log-Mel) to the attended than to the
                unattended talker, per 2 s window
  oracle_tse    g * left + (1 - g) * right at 8 kHz, SI-SDR(i) per attention segment (clipped to +/- 30 dB)
  controls      mirror (hemispheres swapped), shuffle (EEG of another stimulus, same subject -> ~50 %)
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

import config as C
from data import Store, audio_path, load_stereo
from model import System, decision_targets, probe_targets, switch_triangles, window_labels


# ================================================================ inference
@torch.no_grad()
def infer(system, store, listens, device, mirror=False, shuffle=False, probe=False, nofrontal=False):
    system.eval()
    rows, n0 = [], system.enc.n0
    for i in range(0, len(listens), C.EVAL_BATCH):
        chunk = listens[i:i + C.EVAL_BATCH]
        b = store.full_batch(chunk, eeg_from=[store.partner(l) for l in chunk] if shuffle else None, mirror=mirror)
        if nofrontal:                                   # eye-movement control: zero FP1/FPZ/FP2/AF3/AF4
            b["eeg"][:, C.FRONTAL_IDX] = 0.0
        eeg, sp, lab, subj = (torch.from_numpy(b[k]).to(device) for k in ("eeg", "sp", "lab", "subj"))
        out = system.enc(eeg, subj)
        ear_win = {}
        if out["ear"] is not None:
            for w_s in C.EVAL_WINS_S:
                n = int(round(w_s * C.MODEL_FS))
                ear_win[w_s] = F.avg_pool1d(out["ear"][:, None], n, n)[:, 0].cpu().numpy()
        emb = system.speech(sp)
        win = {}
        for w_s in C.EVAL_WINS_S:
            n = int(round(w_s * C.MODEL_FS))
            wl, pur = window_labels(lab, n, n)
            win[w_s] = (system.matcher(out["e"], emb, n, n).cpu().numpy(), wl.cpu().numpy(), pur.cpu().numpy())
        n2 = int(C.MIN_WIN_S * C.MODEL_FS)
        mis = system.matcher(out["e"], torch.roll(emb, 20 * C.MODEL_FS, dims=-1), n2, n2).cpu().numpy()
        _, margin, idx, tr = system.decisions(out["e"], emb, out["slow"], out["ear"])
        target, valid, _, _ = decision_targets(lab, margin.shape[1])
        tri = switch_triangles(lab).cpu().numpy()
        fmse = system.forecast_loss(out, eeg).cpu().numpy()
        pr = None
        if probe:
            aud = torch.from_numpy(b["aud"]).to(device)
            pred = system.probe(aud[:, 0], out["e_full"], out["haz_full"])[..., n0:]
            att, un = probe_targets(aud, lab, n0)
            ea = F.avg_pool1d(((pred - att) ** 2).mean(1, keepdim=True), n2, n2)[:, 0]
            eu = F.avg_pool1d(((pred - un) ** 2).mean(1, keepdim=True), n2, n2)[:, 0]
            em = F.avg_pool1d(((aud[:, 0, :, n0:] - att) ** 2).mean(1, keepdim=True), n2, n2)[:, 0]
            wl, pur = window_labels(lab, n2, n2)
            pr = [x.cpu().numpy() for x in (ea, eu, em, wl, pur)]
        times = C.WARMUP_S + (idx.cpu().numpy() + 1) / C.MODEL_FS
        for j, l in enumerate(chunk):
            presses = np.array([s / C.EEG_FS for s, _, _ in l["segments"]])     # every 179/184 = a key press
            far = np.array([not np.any((presses >= t - C.DEC_WIN_S - C.KEYPRESS_EXCL_S) &
                                       (presses <= t + C.KEYPRESS_EXCL_S)) for t in times])
            rows.append(dict(listen=l, win={w: tuple(a[j] for a in v) for w, v in win.items()}, mis=mis[j],
                             ear_win={w: v[j] for w, v in ear_win.items()}, far=far,
                             margin=margin[j].cpu().numpy(), g=tr["g"][j].cpu().numpy(),
                             target=target[j].cpu().numpy(), valid=valid[j].cpu().numpy(), times=times,
                             haz=out["haz"][j].cpu().numpy(), tri=tri[j], known=(lab[j] >= 0).cpu().numpy(),
                             fmse=float(fmse[j]), probe=None if pr is None else tuple(a[j] for a in pr)))
    return rows


# ================================================================ metrics
def _acc(correct, side):
    side, correct = np.asarray(side), np.asarray(correct, float)
    per = {s: float(correct[side == s].mean()) if np.any(side == s) else float("nan") for s in (0, 1)}
    return dict(balanced=float(np.nanmean([per[0], per[1]])), left=per[0], right=per[1],
                overall=float(correct.mean()) if len(correct) else float("nan"), n=int(len(correct)))


def matching_metrics(rows, w):
    corr, side, att_male = [], [], []
    for r in rows:
        sc, wl, pur = r["win"][w]
        v = pur >= C.MIN_PURITY
        k = np.arange(len(wl))
        corr.append((sc[wl, k] > sc[1 - wl, k])[v]); side.append(wl[v])
        left_male = r["listen"]["left_gender"] == "male"
        att_male.append((wl[v] == 0) == left_male)
    corr, side, att_male = np.concatenate(corr), np.concatenate(side), np.concatenate(att_male)
    out = _acc(corr, side)
    out["attended_male"] = float(corr[att_male].mean()) if att_male.any() else float("nan")
    out["attended_female"] = float(corr[~att_male].mean()) if (~att_male).any() else float("nan")
    return out


def mismatch_metric(rows):
    corr, side = [], []
    for r in rows:
        sc, wl, pur = r["win"][C.MIN_WIN_S]
        v = pur >= C.MIN_PURITY
        k = np.arange(len(wl))
        corr.append((sc[wl, k] > r["mis"][wl, k])[v]); side.append(wl[v])
    return _acc(np.concatenate(corr), np.concatenate(side))


def _switches(side, valid, times):
    return [(times[n], side[n]) for n in range(1, len(side)) if valid[n] and valid[n - 1] and side[n] != side[n - 1]]


def ear_metrics(rows, w):
    """Side-aware ear head alone: sign of its mean logit per w-s window vs the window's attended ear."""
    corr, side = [], []
    for r in rows:
        _, wl, pur = r["win"][w]
        v = pur >= C.MIN_PURITY
        corr.append(((r["ear_win"][w] > 0).astype(int) == wl)[v]); side.append(wl[v])
    return _acc(np.concatenate(corr), np.concatenate(side))


def gate_metrics(rows, source, far_only=False):
    corr, sides, n_match, n_pred, n_gt, lat = [], [], 0, 0, 0, []
    for r in rows:
        v = r["valid"] & r["far"] if far_only else r["valid"]
        true = (r["target"] < 0.5).astype(int)
        pred = (r["g"] < 0.5).astype(int) if source == "tracker" else (r["margin"] < 0).astype(int)
        corr.append((pred == true)[v]); sides.append(true[v])
        gt, pr = _switches(true, v, r["times"]), _switches(pred, np.ones_like(v), r["times"])
        used = set()
        for tg, sg in gt:
            for k, (tp, spd) in enumerate(pr):
                if k not in used and tg <= tp <= tg + C.SWITCH_TOL_S and spd == sg:
                    used.add(k); lat.append(tp - tg)
                    break
        n_match, n_pred, n_gt = n_match + len(used), n_pred + len(pr), n_gt + len(gt)
    out = _acc(np.concatenate(corr), np.concatenate(sides))
    out.update(switch_f1=2 * n_match / max(n_pred + n_gt, 1), switch_latency_s=float(np.mean(lat)) if lat else float("nan"),
               n_pred_switches=n_pred, n_true_switches=n_gt)
    return out


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def hazard_metric(rows):
    """Frames within 1 s of a switch (triangle >= 0.8) vs frames > 5 s from any switch, labels known."""
    pos, neg = [], []
    for r in rows:
        pos.append(r["haz"][(r["tri"] >= 0.8) & r["known"]]); neg.append(r["haz"][(r["tri"] == 0) & r["known"]])
    return auroc(np.concatenate(pos), np.concatenate(neg))


def probe_metrics(rows):
    corr, side, gain = [], [], []
    for r in rows:
        ea, eu, em, wl, pur = r["probe"]
        v = pur >= C.MIN_PURITY
        corr.append((ea < eu)[v]); side.append(wl[v]); gain.append((em - ea)[v])
    out = _acc(np.concatenate(corr), np.concatenate(side))
    out["mse_gain_vs_mixture"] = float(np.concatenate(gain).mean())   # > 0: closer to the attended talker than the mixture
    return out


def _si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-8) * ref
    return 10 * np.log10((proj @ proj + 1e-8) / ((est - proj) @ (est - proj) + 1e-8))


def oracle_tse(rows):
    audio, res = {}, {"tracker": [], "window": [], "always_left": [], "mixture": []}
    for r in rows:
        l = r["listen"]
        if l["trigger"] not in audio:
            x = load_stereo(audio_path(l["mix_file"]))
            audio[l["trigger"]] = resample_poly(x, 1, C.SR // C.METRIC_SR, axis=1).astype(np.float32)
        x = audio[l["trigger"]]
        n = min(x.shape[1], int(C.TRIAL_SAMPLES / C.EEG_FS * C.METRIC_SR))
        t = np.arange(n) / C.METRIC_SR
        lab = l["labels"][np.minimum((t * C.EEG_FS).astype(int), C.TRIAL_SAMPLES - 1)]
        lab = np.where(t >= r["times"][0], lab, -1)
        target = np.where(lab == 0, x[0, :n], x[1, :n])
        gates = {"tracker": r["g"], "window": (r["margin"] > 0).astype(float), "always_left": np.ones_like(r["g"])}
        bounds = np.flatnonzero(np.diff(np.concatenate([[-2], lab, [-2]])) != 0)
        segs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if lab[a] >= 0 and b - a >= C.MIN_SEG_S * C.METRIC_SR]
        g_audio = {k: np.interp(t, r["times"], v) for k, v in gates.items()}
        for a, b in segs:
            ref = target[a:b]
            res["mixture"].append(_si_sdr(x[0, a:b] + x[1, a:b], ref))
            for k, g in g_audio.items():
                res[k].append(_si_sdr(g[a:b] * x[0, a:b] + (1 - g[a:b]) * x[1, a:b], ref))
    cap = C.SI_SDR_CAP
    mix = np.clip(np.array(res["mixture"]), -cap, cap)
    out = {}
    for k, v in res.items():
        if k != "mixture":
            v = np.clip(np.array(v), -cap, cap)
            out[k] = dict(si_sdr=float(v.mean()), si_sdri=float((v - mix).mean()), si_sdr_median=float(np.median(v)),
                          n_segments=len(v))
    return out


def summarize(rows, audio=False):
    s = {f"match_{w}s": matching_metrics(rows, w) for w in C.EVAL_WINS_S}
    s["mismatch_2s"] = mismatch_metric(rows)
    s["gate_tracker"] = gate_metrics(rows, "tracker")
    s["gate_window"] = gate_metrics(rows, "window")
    s["gate_tracker_far"] = gate_metrics(rows, "tracker", far_only=True)   # no key press near the decision
    if rows and rows[0]["ear_win"]:
        for w in C.EVAL_WINS_S:
            s[f"ear_{w}s"] = ear_metrics(rows, w)
    s["hazard_auroc"] = hazard_metric(rows)
    s["forecast_mse"] = float(np.mean([r["fmse"] for r in rows]))
    if rows and rows[0]["probe"] is not None:
        s["probe"] = probe_metrics(rows)
    if audio:
        s["oracle_tse"] = oracle_tse(rows)
    return s


def evaluate_split(system, store, listens, device, probe=False):
    """Compact validation for train.py."""
    s = summarize(infer(system, store, listens, device, probe=probe))
    out = dict(match_2s=s["match_2.0s"]["balanced"], match_4s=s["match_4.0s"]["balanced"],
               match_2s_right=s["match_2.0s"]["right"], mismatch_2s=s["mismatch_2s"]["balanced"],
               gate=s["gate_tracker"]["balanced"], switch_f1=s["gate_tracker"]["switch_f1"],
               hazard_auroc=s["hazard_auroc"], neg_forecast=-s["forecast_mse"])
    out["stage1"] = out["match_2s"]
    if "ear_2.0s" in s:
        out["ear_2s"] = s["ear_2.0s"]["balanced"]
        out["stage1"] = (out["match_2s"] + out["ear_2s"]) / 2
    if "probe" in s:
        out.update(probe=s["probe"]["balanced"], probe_right=s["probe"]["right"])
    return out


# ================================================================ main
def find_checkpoint(run, stage):
    d = C.CKPT_DIR / run
    for k in ([stage] if stage is not None else [3, 2, 1, 0]):
        if (d / f"stage{k}_best.pt").exists():
            return d / f"stage{k}_best.pt"
    raise FileNotFoundError(f"no best checkpoint in {d}")


def _fmt(x):
    return f"{100 * x:5.1f}" if isinstance(x, float) and not np.isnan(x) else "  -  "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", type=int, default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--controls", nargs="*", default=["mirror", "shuffle", "nofrontal"])
    ap.add_argument("--no_audio", action="store_true")
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = find_checkpoint(args.run, args.stage)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    stage, probe = ck["stage"], ck["stage"] == 3
    store = Store(need_audio=probe)
    listens = store.split(args.split)[:args.max_listens]
    side = ck.get("side", "blind")
    system = System(len(store.subjects), store.n_feat, ck["time"], ck["switch"], bool(ck.get("probe_eeg", 1)),
                    side).to(device)
    system.load_state_dict(ck["model"])
    print(f"{path} (stage {stage}, time {ck['time']}, switch {ck['switch']}, side {side}), "
          f"{len(listens)} {args.split} listens")

    results = dict(checkpoint=str(path), run=args.run, stage=stage, time=ck["time"], switch=ck["switch"], side=side,
                   probe_eeg=ck.get("probe_eeg", 1), seed=ck.get("seed"), split=args.split, n_listens=len(listens),
                   normal=summarize(infer(system, store, listens, device, probe=probe),
                                    audio=not args.no_audio and stage >= 2))
    for c in args.controls:
        results[c] = summarize(infer(system, store, listens, device, mirror=c == "mirror", shuffle=c == "shuffle",
                                     probe=probe, nofrontal=c == "nofrontal"))
    out = C.OUT_DIR / (args.tag or f"{args.split}_{args.run}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=1)

    print("\nmatching accuracy (%): balanced | attend-left | attend-right")
    for cond in ["normal"] + list(args.controls):
        for w in C.EVAL_WINS_S:
            m = results[cond][f"match_{w}s"]
            print(f"  {cond:8s} {w:3.1f} s  {_fmt(m['balanced'])} | {_fmt(m['left'])} | {_fmt(m['right'])}   n={m['n']}")
    n = results["normal"]
    print(f"\nmismatch 2 s: {_fmt(n['mismatch_2s']['balanced'])}   hazard AUROC: {n['hazard_auroc']:.3f}   "
          f"forecast MSE: {n['forecast_mse']:.4f}")
    for cond in ["normal"] + list(args.controls):
        if "ear_2.0s" in results[cond]:
            print(f"ear head [{cond:9s}] " + "  ".join(
                f"{w:.0f} s {_fmt(results[cond][f'ear_{w}s']['balanced'])} (R {_fmt(results[cond][f'ear_{w}s']['right'])})"
                for w in C.EVAL_WINS_S))
    if stage >= 2:
        for cond in ["normal"] + list(args.controls):
            g, gf = results[cond]["gate_tracker"], results[cond]["gate_tracker_far"]
            print(f"gate [{cond:9s}] balanced {_fmt(g['balanced'])}  right {_fmt(g['right'])}  "
                  f"far from key presses {_fmt(gf['balanced'])} (n={gf['n']})")
        for src in ("gate_window", "gate_tracker"):
            g = n[src]
            print(f"{src:13s} balanced {_fmt(g['balanced'])}  right {_fmt(g['right'])}  Sw-F1 {_fmt(g['switch_f1'])}"
                  f"  latency {g['switch_latency_s']:.2f} s")
    for cond in ["normal"] + list(args.controls):
        if "probe" in results[cond]:
            p = results[cond]["probe"]
            print(f"probe [{cond:7s}] balanced {_fmt(p['balanced'])}  left {_fmt(p['left'])}  right {_fmt(p['right'])}"
                  f"  MSE gain vs mixture {p['mse_gain_vs_mixture']:.3f}")
    for k, v in n.get("oracle_tse", {}).items():
        print(f"oracle TSE [{k:11s}] SI-SDR {v['si_sdr']:6.2f} dB  SI-SDRi {v['si_sdri']:6.2f} dB")
    print(f"-> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
