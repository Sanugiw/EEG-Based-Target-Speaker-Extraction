"""Standalone evaluation of Encoder_NODE - no TSE pipeline needed.

The two clean talker streams (wav channel 0 = left, 1 = right) stand in for a perfect separator.

    python evaluate.py                              # best checkpoint of the latest stage, test split
    python evaluate.py --stage 1 --split val --no_audio
    python evaluate.py --core gru --tag gru_test    # an ablation
    python evaluate.py --max_listens 12 --no_audio  # quick smoke test

Metrics (all on whole 60 s trials, after the INIT_S warm-up):
  match_<w>s     attended talker's score > unattended talker's, non-overlapping w-second windows with label
                 purity >= MIN_PURITY. "balanced" = mean of attend-left and attend-right accuracy; the left
                 talker is louder in most stimuli, so attend-right is the honest one.
  mismatch_1s    attended talker now vs the same talker 20 s away (does the EEG track speech at all?)
  gate_tracker   decision every DEC_HOP_S from the tracker (stage >= 2), gate_window = sign of the 1 s margin
  switch         Sw-F1 and latency (SGAD): a predicted switch to the right side within SWITCH_TOL_S after a
                 key press is a hit
  oracle_tse     output = g * left + (1 - g) * right at 8 kHz, SI-SDR(i) per attention segment against the
                 attended talker (what a perfect separator would give with this gate), vs "always left".
                 Each segment is clipped to +/- SI_SDR_CAP: a correct gate on clean streams is exact (+inf)
  controls       mirror (hemispheres swapped: should barely change), shuffle (EEG of another stimulus from the
                 same subject: should fall to ~50 %)
  breakdowns     attended gender, file set (left male = mix 001-030, left female = mix 031-060)
"""
import argparse
import json

import numpy as np
import torch
from scipy.signal import resample_poly

import config as C
from data import Store, audio_path, load_stereo
from model import System, decision_targets, window_labels


# ================================================================ inference over whole trials
@torch.no_grad()
def infer(system, store, listens, device, mirror=False, shuffle=False):
    system.eval()
    rows = []
    for i in range(0, len(listens), C.EVAL_BATCH):
        chunk = listens[i:i + C.EVAL_BATCH]
        src = [store.partner(l) for l in chunk] if shuffle else None
        b = store.full_batch(chunk, eeg_from=src, mirror=mirror)
        eeg, sp, lab, subj = (torch.from_numpy(b[k]).to(device) for k in ("eeg", "sp", "lab", "subj"))
        out = system.enc(eeg, subj)
        emb = system.speech(sp)
        win = {}
        for w_s in C.EVAL_WINS_S:
            n = int(round(w_s * C.MODEL_FS))
            sc = system.matcher(out["e"], emb, n, n)
            wl, pur = window_labels(lab, n, n)
            win[w_s] = (sc.cpu().numpy(), wl.cpu().numpy(), pur.cpu().numpy())
        shifted = torch.roll(emb, shifts=20 * C.MODEL_FS, dims=-1)
        mis = system.matcher(out["e"], shifted, C.MODEL_FS, C.MODEL_FS).cpu().numpy()
        _, margin, idx, tr = system.decisions(out["e"], emb, out["slow"])
        target, valid, _ = decision_targets(lab, margin.shape[1])
        fmse = system.forecast_loss(out, eeg).cpu().numpy()
        times = C.INIT_S + (idx.cpu().numpy() + 1) / C.MODEL_FS            # seconds from trial start
        for j, l in enumerate(chunk):
            rows.append(dict(listen=l, win={w: tuple(a[j] for a in v) for w, v in win.items()}, mis=mis[j],
                             margin=margin[j].cpu().numpy(), g=tr["g"][j].cpu().numpy(),
                             p_sw=tr["p_sw"][j].cpu().numpy(), target=target[j].cpu().numpy(),
                             valid=valid[j].cpu().numpy(), times=times, fmse=float(fmse[j])))
    return rows


# ================================================================ metrics
def _acc(correct, side):
    side, correct = np.asarray(side), np.asarray(correct, float)
    per = {s: float(correct[side == s].mean()) if np.any(side == s) else float("nan") for s in (0, 1)}
    return dict(balanced=float(np.nanmean([per[0], per[1]])), left=per[0], right=per[1],
                overall=float(correct.mean()) if len(correct) else float("nan"), n=int(len(correct)))


def _other(g):
    return "female" if g == "male" else "male"


def matching_metrics(rows, w):
    corr, side, att_gender, left_gender = [], [], [], []
    for r in rows:
        sc, wl, pur = r["win"][w]
        v = pur >= C.MIN_PURITY
        k = np.arange(len(wl))
        c = sc[wl, k] > sc[1 - wl, k]
        corr.append(c[v]); side.append(wl[v])
        lg = r["listen"]["left_gender"]
        att_gender.append(np.where(wl[v] == 0, lg, _other(lg)))
        left_gender.append(np.full(int(v.sum()), lg))
    corr, side = np.concatenate(corr), np.concatenate(side)
    att_gender, left_gender = np.concatenate(att_gender), np.concatenate(left_gender)
    out = _acc(corr, side)
    out["attended_male"] = float(corr[att_gender == "male"].mean()) if np.any(att_gender == "male") else float("nan")
    out["attended_female"] = float(corr[att_gender == "female"].mean()) if np.any(att_gender == "female") else float("nan")
    for lg, name in (("male", "mix001_030"), ("female", "mix031_060")):
        m = left_gender == lg
        out[name] = _acc(corr[m], side[m])["balanced"] if m.any() else float("nan")
    return out


def mismatch_metric(rows):
    corr, side = [], []
    for r in rows:
        sc, wl, pur = r["win"][1.0]
        v = pur >= C.MIN_PURITY
        k = np.arange(len(wl))
        corr.append((sc[wl, k] > r["mis"][wl, k])[v]); side.append(wl[v])
    return _acc(np.concatenate(corr), np.concatenate(side))


def _switches(side, valid, times):
    return [(times[n], side[n]) for n in range(1, len(side))
            if valid[n] and valid[n - 1] and side[n] != side[n - 1]]


def gate_metrics(rows, source):
    corr, sides, n_match, n_pred, n_gt, lat = [], [], 0, 0, 0, []
    for r in rows:
        v = r["valid"]
        true = (r["target"] < 0.5).astype(int)                       # 0 = stream 0 (left) attended
        pred = (r["g"] < 0.5).astype(int) if source == "tracker" else (r["margin"] < 0).astype(int)
        corr.append((pred == true)[v]); sides.append(true[v])
        gt = _switches(true, v, r["times"])
        pr = _switches(pred, np.ones_like(v), r["times"])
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


def _si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-8) * ref
    return 10 * np.log10((proj @ proj + 1e-8) / ((est - proj) @ (est - proj) + 1e-8))


def oracle_tse(rows, store):
    """g at decision times -> 8 kHz gain; output = g * left + (1 - g) * right; SI-SDR per attention segment."""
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
        if k == "mixture":
            continue
        v = np.clip(np.array(v), -cap, cap)
        out[k] = dict(si_sdr=float(v.mean()), si_sdri=float((v - mix).mean()), si_sdr_median=float(np.median(v)),
                      n_segments=len(v))
    return out


def summarize(rows, store=None, audio=False):
    s = {f"match_{w}s": matching_metrics(rows, w) for w in C.EVAL_WINS_S}
    s["mismatch_1s"] = mismatch_metric(rows)
    s["gate_tracker"] = gate_metrics(rows, "tracker")
    s["gate_window"] = gate_metrics(rows, "window")
    s["forecast_mse"] = float(np.mean([r["fmse"] for r in rows]))
    if audio:
        s["oracle_tse"] = oracle_tse(rows, store)
    return s


def evaluate_split(system, store, listens, device):
    """Compact validation used by train.py."""
    s = summarize(infer(system, store, listens, device))
    return dict(match_1s=s["match_1.0s"]["balanced"], match_4s=s["match_4.0s"]["balanced"],
                match_1s_right=s["match_1.0s"]["right"], mismatch_1s=s["mismatch_1s"]["balanced"],
                gate=s["gate_tracker"]["balanced"], switch_f1=s["gate_tracker"]["switch_f1"],
                forecast=s["forecast_mse"])


# ================================================================ main
def find_checkpoint(run, stage):
    d = C.CKPT_DIR / run
    stages = [stage] if stage is not None else [3, 2, 1, 0]
    for k in stages:
        p = d / f"stage{k}_best.pt"
        if p.exists():
            return p, k
    raise FileNotFoundError(f"no best checkpoint for stage(s) {stages} in {d}")


def _fmt(x):
    return f"{100 * x:5.1f}" if isinstance(x, float) and not np.isnan(x) else "  -  "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default=C.CORE, choices=["cde", "cde_raw", "gru", "none", "dconv", "ssm"])
    ap.add_argument("--run", default=None, help="checkpoint folder name (default: the core name)")
    ap.add_argument("--stage", type=int, default=None, help="checkpoint stage (default: latest available)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--speech", default=C.SPEECH, help="mel, env or <name> (cache/Encoder_NODE/speech_<name>.npz)")
    ap.add_argument("--controls", nargs="*", default=["mirror", "shuffle"])
    ap.add_argument("--no_audio", action="store_true")
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = Store(args.speech)
    listens = store.split(args.split)[:args.max_listens]
    path, stage = (args.ckpt, None) if args.ckpt else find_checkpoint(args.run or args.core, args.stage)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("speech", args.speech) != args.speech:
        raise ValueError(f"{path} was trained with --speech {ck['speech']}, evaluate with the same")
    system = System(len(store.subjects), store.n_feat, ck.get("core", args.core)).to(device)
    system.load_state_dict(ck["model"])
    stage = ck.get("stage", stage)
    print(f"{path} (stage {stage}), {len(listens)} {args.split} listens")

    results = {"checkpoint": str(path), "stage": stage, "split": args.split, "n_listens": len(listens),
               "normal": summarize(infer(system, store, listens, device), store, audio=not args.no_audio)}
    for c in args.controls:
        results[c] = summarize(infer(system, store, listens, device, mirror=c == "mirror", shuffle=c == "shuffle"))

    tag = args.tag or f"{args.split}_{args.run or ck.get('core', args.core)}_stage{stage}"
    out = C.OUT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=1)

    print("\nmatching accuracy (%): balanced | attend-left | attend-right")
    for cond in ["normal"] + list(args.controls):
        for w in C.EVAL_WINS_S:
            m = results[cond][f"match_{w}s"]
            print(f"  {cond:8s} {w:3.1f} s  {_fmt(m['balanced'])} | {_fmt(m['left'])} | {_fmt(m['right'])}   n={m['n']}")
    n = results["normal"]
    print(f"\nmismatch 1 s: {_fmt(n['mismatch_1s']['balanced'])}   forecast MSE: {n['forecast_mse']:.4f}")
    for src in ("gate_window", "gate_tracker"):
        g = n[src]
        print(f"{src:13s} balanced {_fmt(g['balanced'])}  right {_fmt(g['right'])}  Sw-F1 {_fmt(g['switch_f1'])}"
              f"  latency {g['switch_latency_s']:.2f} s")
    if "oracle_tse" in n:
        for k, v in n["oracle_tse"].items():
            print(f"oracle TSE [{k:11s}] SI-SDR {v['si_sdr']:6.2f} dB (median {v['si_sdr_median']:6.2f})"
                  f"  SI-SDRi {v['si_sdri']:6.2f} dB  (segments clipped to +/-{C.SI_SDR_CAP:.0f} dB)")
    if stage is not None and stage < 2:
        print("(tracker untrained before stage 2: read gate_window, not gate_tracker)")
    print(f"-> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
