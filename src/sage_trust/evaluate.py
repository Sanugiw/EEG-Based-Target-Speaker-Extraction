"""Evaluation and comparison of the SAGE arms on the held-out listens.

    $PY evaluate.py --arm baseline trust_posneg --seed 42      # metrics + stress tests + trial probe -> *_metrics.json
    $PY evaluate.py --arm random_init --seed 42                # untrained encoder, probe only (reference floor)
    $PY evaluate.py --summarize                                # table over every finished arm / seed -> summary.md / .csv

Per arm (all on the test listens of the split, 4 s windows every 2 s, overlap-averaged, MC-dropout uncertainty):
  * SAGE metrics (notebook definitions): per-sample accuracy / balanced accuracy / left-F1 of the thresholded gate,
    switch precision / recall / F1 / mean |latency| of the p_switch peaks (tolerance 1 s, refractory 1 s)
  * majority_acc    : always predict the more frequent side of the test set (the bar a bias-only model reaches)
  * roll_acc        : EEG of every test trial circularly shifted by 30 s, scored against the UNSHIFTED labels
                      (TRUST paper, test-time EEG shuffle); a model that reads time-aligned attention evidence drops to
                      ~chance, one that does not depend on alignment stays put
  * mismatch_acc    : predictions of trial i scored against the labels of another test trial of the same subject
  * probe_trial_acc : linear probe that predicts WHICH trial of the subject an EEG chunk came from, from the mean
                      aligned features of 1 s chunks (train: first 36 s, test: last 20 s of the same trials);
                      the paper's trial-identity diagnostic (chance = 1/n_trials)
"""
import argparse
import json

import numpy as np
import torch
from scipy.signal import find_peaks

import config as C
import data as D
from model import SAGE, estimate_gate_uncertainty
from train import DEV, amp, paths, seed_all

ARMS = ["baseline", "trust_none", "trust_pos", "trust_posneg", "trustany_none", "trustany_pos", "trustany_posneg",
        "trustft_none", "trustft_pos", "trustftany_none", "trustftany_pos"]
KEYS = ["accuracy", "balanced_accuracy", "left_f1", "switch_f1", "switch_precision", "switch_recall",
        "mean_abs_latency_s", "majority_acc", "roll_acc", "mismatch_acc", "probe_trial_acc"]


def load_model(args, cfg, name):
    if name == "random_init":
        seed_all(args.seed)
        return SAGE(cfg).to(DEV).eval()
    ck = torch.load(paths(args, name)[0], map_location=DEV, weights_only=False)
    model = SAGE(cfg, embed_dim=ck["embed_dim"]).to(DEV)
    model.load_state_dict(ck["model_state"])
    return model.eval()


@torch.inference_mode()
def predict_trial(model, eeg, cfg):
    """eeg (62, 7680) -> overlap-averaged gate and p_switch (7680,)."""
    starts = D.window_starts(C.TRIAL_SAMPLES, cfg.win, cfg.stride)
    gate, psw, cnt = (np.zeros(C.TRIAL_SAMPLES) for _ in range(3))
    for i in range(0, len(starts), cfg.batch_size):
        ss = starts[i:i + cfg.batch_size]
        x = torch.from_numpy(np.stack([eeg[:, s:s + cfg.win] for s in ss])).to(DEV)
        with amp(cfg):
            out = model(x)
            mean_gate, _ = estimate_gate_uncertainty(model, x, cfg.mc_eval)
        g, p = mean_gate[:, 0].float().cpu().numpy(), out["p_switch"][:, 0].float().cpu().numpy()
        for r, s in enumerate(ss):
            gate[s:s + cfg.win] += g[r]
            psw[s:s + cfg.win] += p[r]
            cnt[s:s + cfg.win] += 1
    return gate / cnt, psw / cnt


def match_switches(true, det, tol):
    free, lat = set(range(len(det))), []
    for t in true:
        c = [i for i in free if abs(int(det[i]) - int(t)) <= tol]
        if c:
            best = min(c, key=lambda i: abs(int(det[i]) - int(t)))
            free.remove(best)
            lat.append(int(det[best]) - int(t))
    return lat, len(det) - len(lat), len(true) - len(lat)


def trial_probe(model, recs, cfg):
    """Mean over subjects of the held-out-time accuracy of a linear trial-index classifier on aligned features."""
    accs = []
    for s, r in recs.items():
        feats = []
        with torch.no_grad():
            for l in r["listens"]:
                x = torch.from_numpy(np.array(r["eeg"][l["trial"]])[None]).to(DEV)
                f = model.encode(x)[0].cpu().numpy()                                    # (64, 7680)
                feats.append(f[:, :60 * C.FS].reshape(f.shape[0], 60, C.FS).mean(-1).T)  # (60 chunks, 64)
        X, y = np.stack(feats), np.arange(len(feats))
        tr_x, te_x = X[:, :36].reshape(-1, X.shape[-1]), X[:, 40:].reshape(-1, X.shape[-1])
        tr_y, te_y = np.repeat(y, 36), np.repeat(y, X.shape[1] - 40)
        mu, sd = tr_x.mean(0), tr_x.std(0) + 1e-6
        tr_x, te_x = (tr_x - mu) / sd, (te_x - mu) / sd
        W = torch.zeros(X.shape[-1], len(y), device=DEV, requires_grad=True)
        b = torch.zeros(len(y), device=DEV, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-3)
        xt, yt = torch.tensor(tr_x, dtype=torch.float32, device=DEV), torch.tensor(tr_y, device=DEV)
        for _ in range(300):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(xt @ W + b, yt).backward()
            opt.step()
        pred = (torch.tensor(te_x, dtype=torch.float32, device=DEV) @ W + b).argmax(1).cpu().numpy()
        accs.append(float((pred == te_y).mean()))
    return float(np.mean(accs)), float(np.mean([1 / len(r["listens"]) for r in recs.values()]))


def evaluate_arm(args, cfg, recs, te, name):
    model = load_model(args, cfg, name)
    out = dict(arm=name, seed=args.seed, split=args.split)
    if name != "random_init":
        shift = 30 * C.FS
        t_all, p_all, rolled, per_trial, lat_all, fp, fn, preds = [], [], [], [], [], 0, 0, {}
        for l in te:
            eeg = np.array(l["subject_eeg"][l["trial"]])
            g, psw = predict_trial(model, eeg, cfg)
            g_roll, _ = predict_trial(model, np.roll(eeg, shift, axis=1), cfg)
            det, _ = find_peaks(psw, height=0.5, distance=C.FS)
            lat, f_p, f_n = match_switches(l["switch_points"], det, C.FS)
            lat_all, fp, fn = lat_all + lat, fp + f_p, fn + f_n
            pred = (g >= 0.5).astype(np.float32)
            t_all.append(l["gate"]), p_all.append(pred), rolled.append((g_roll >= 0.5).astype(np.float32))
            preds.setdefault(l["subject"], []).append((pred, l["gate"]))
            per_trial.append(dict(subject=l["subject"], trial=l["trial"], correct=int((pred == l["gate"]).sum())))
        t, p, r = np.concatenate(t_all), np.concatenate(p_all), np.concatenate(rolled)
        tp, tn = int(((p == 1) & (t == 1)).sum()), int(((p == 0) & (t == 0)).sum())
        fpx, fnx = int(((p == 1) & (t == 0)).sum()), int(((p == 0) & (t == 1)).sum())
        rec_l, rec_r, prec = tp / max(tp + fnx, 1), tn / max(tn + fpx, 1), tp / max(tp + fpx, 1)
        sp, sr = len(lat_all) / max(len(lat_all) + fp, 1), len(lat_all) / max(len(lat_all) + fn, 1)
        mism = [float((pi == lj).mean()) for v in preds.values() for i, (pi, _) in enumerate(v)
                for j, (_, lj) in enumerate(v) if i != j]
        out.update(accuracy=(tp + tn) / len(t), balanced_accuracy=0.5 * (rec_l + rec_r),
                   left_f1=2 * prec * rec_l / max(prec + rec_l, 1e-12), switch_precision=sp, switch_recall=sr,
                   switch_f1=2 * sp * sr / max(sp + sr, 1e-12),
                   mean_abs_latency_s=float(np.mean(np.abs(lat_all))) / C.FS if lat_all else float("nan"),
                   majority_acc=max(t.mean(), 1 - t.mean()).item(), roll_acc=float((r == t).mean()),
                   mismatch_acc=float(np.mean(mism)) if mism else float("nan"), n_test_listens=len(te),
                   per_trial=per_trial)
    out["probe_trial_acc"], out["probe_chance"] = trial_probe(model, recs, cfg)
    sub = args.split + (f"_{args.tag}" if args.tag else "")
    (C.RESULT_DIR / sub).mkdir(parents=True, exist_ok=True)
    (C.RESULT_DIR / sub / f"{name}_seed{args.seed}_metrics.json").write_text(json.dumps(out, indent=1))
    print(f"[{name}] " + "  ".join(f"{k}={out[k]:.4f}" for k in KEYS if k in out))


# ============================================================================ summary over seeds
def summarize(args):
    sub = args.split + (f"_{args.tag}" if args.tag else "")
    files = sorted((C.RESULT_DIR / sub).glob("*_metrics.json"))
    runs = [json.loads(f.read_text()) for f in files]
    arms = [a for a in ARMS + ["random_init"] if any(r["arm"] == a for r in runs)]
    rng = np.random.default_rng(0)
    lines = [f"# SAGE vs SAGE + TRUST   (split = {args.split}, n seeds per arm shown in column n)\n",
             "| arm | n | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    csv = ["arm,n," + ",".join(f"{k}_mean,{k}_std" for k in KEYS)]
    for a in arms:
        rs = [r for r in runs if r["arm"] == a]
        cells, row = [], [a, str(len(rs))]
        for k in KEYS:
            v = np.array([r[k] for r in rs if k in r], float)
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "–")
            row += [f"{v.mean():.5f}", f"{v.std():.5f}"] if len(v) else ["", ""]
        lines.append(f"| {a} | {len(rs)} | " + " | ".join(cells) + " |")
        csv.append(",".join(row))
    base = {r["seed"]: r for r in runs if r["arm"] == "baseline"}
    lines += ["", "## Paired difference to baseline (per-trial test accuracy, pooled over seeds, bootstrap over trials)",
              "| arm | mean accuracy diff | 95 % CI | per-seed diff of overall accuracy |", "|---|---|---|---|"]
    for a in arms:
        if a in ("baseline", "random_init"):
            continue
        diffs, per_seed = [], []
        for r in (r for r in runs if r["arm"] == a and r["seed"] in base):
            b = {(t["subject"], t["trial"]): t["correct"] for t in base[r["seed"]]["per_trial"]}
            diffs += [(t["correct"] - b[(t["subject"], t["trial"])]) / C.TRIAL_SAMPLES for t in r["per_trial"]]
            per_seed.append(f"{r['seed']}: {r['accuracy'] - base[r['seed']]['accuracy']:+.3f}")
        if diffs:
            d = np.array(diffs)
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            lines.append(f"| {a} | {d.mean():+.4f} | [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] | {', '.join(per_seed)} |")
    lines += ["", "Bootstrap resamples test trials; the same trials recur across seeds, so the CI is optimistic (not independent)."]
    (C.RESULT_DIR / sub / "summary.md").write_text("\n".join(lines))
    (C.RESULT_DIR / sub / "summary.csv").write_text("\n".join(csv))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=["baseline", "trust_posneg"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["trial", "stimulus"], default="trial")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
    else:
        cfg = C.Cfg()
        recs = D.load_records(args.subjects)
        _, _, te = D.make_split(recs, args.split, args.seed)
        for name in args.arm:
            evaluate_arm(args, cfg, recs, te, name)
