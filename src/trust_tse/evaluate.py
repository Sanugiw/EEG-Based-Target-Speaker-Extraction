"""Evaluation of the arms on the 136 test listens (3410 windows of 2 s, purity >= 0.8, stimuli never seen in training).

    PY=../../.venv/bin/python
    $PY evaluate.py --arm e2e two_none two_cw random_init --seed 42   # -> results/trust_tse/<arm>_seed<k>_eval.{npz,json}
    $PY evaluate.py --summarize                                       # -> results/trust_tse/summary.md / summary.csv
    $PY evaluate.py --smoke ...                                       # 3 subjects, matching train.py --smoke

Metrics (paper, Sec. 5.1.3; "correct" = SI-SDR(est, s_att) > SI-SDR(est, s_ign)):
  acc                selection accuracy                       sdr_att_all      mean SI-SDR(est, s_att) over all windows
  sdr_att_correct    SI-SDR(est, s_att) over correct windows   sdr_ign_wrong    SI-SDR(est, s_ign) over wrong windows
Stress tests (the paper's Table 4 idea): the same arm with the EEG of the same trial >= 28 s away ("shuffle") and with
all-zero EEG ("zero"); a model that reads time-aligned attention evidence falls to ~50 %, one that does not stays put.
probe_trial_acc: linear classifier that predicts WHICH test listen of a subject an EEG chunk came from, from the mean
F_theta features of 1 s chunks (train 0-36 s, test 40-60 s); chance 1/8. random_init = untrained encoder (floor).
Trivial references: always-left accuracy, and "pick the louder talker" accuracy (checks the level imbalance of the files).
Confidence intervals: bootstrap over test listens (windows of one listen are not independent).
"""
import argparse
import json

import numpy as np
import torch

import config as C
import data as D
import model as M
from train import DEV, amp, eval_loader, paths, seed_all, to_dev

MODES = ["normal", "shuffle", "zero"]
ARMS = ["e2e", "two_none", "two_cw"]
NAMES = {"e2e": "A end-to-end", "two_none": "B two-stage (no CW)", "two_cw": "C TRUST-TSE (two-stage + CW)"}


def load_net(args, cfg, name):
    net = M.Net(cfg).to(DEV)
    if name == "random_init":
        seed_all(args.seed)
        net = M.Net(cfg).to(DEV)
    else:
        net.load_state_dict(torch.load(paths(args, name)[0], map_location=DEV, weights_only=False)["model_state"])
    return net.eval()


@torch.no_grad()
def run_mode(net, te, pool, cfg, mode):
    att, ign, loud, left, lid = [], [], [], [], []
    for b in eval_loader(D.Windows(te, pool, cfg, eeg_mode=mode), cfg):
        b = to_dev(b)
        with amp():
            est, _ = net(b["mix"], b["eeg"])
        att.append(M.si_sdr(est, b["s_att"]).cpu()), ign.append(M.si_sdr(est, b["s_ign"]).cpu())
        loud.append((b["s_att"].pow(2).mean(-1) > b["s_ign"].pow(2).mean(-1)).cpu()), left.append(b["left"].cpu()), lid.append(b["listen"].cpu())
    return [torch.cat(x).numpy() for x in (att, ign, loud, left, lid)]


def metrics(att, ign):
    ok = att > ign
    return dict(acc=float(ok.mean()), sdr_att_all=float(att.mean()),
                sdr_att_correct=float(att[ok].mean()) if ok.any() else float("nan"),
                sdr_ign_wrong=float(ign[~ok].mean()) if (~ok).any() else float("nan"))


@torch.no_grad()
def trial_probe(net, te):
    accs = []
    for s in sorted({l["subject"] for l in te}):
        ls, feats = [l for l in te if l["subject"] == s], []
        for l in ls:
            x = (np.array(l["eeg"][l["trial"]]) - l["mean"][:, None]) / l["std"][:, None]
            f = net.eeg_enc(torch.from_numpy(np.clip(x, -10, 10).astype(np.float32))[None].to(DEV))[0].cpu().numpy()
            feats.append(f[:, :60 * C.FS].reshape(f.shape[0], 60, C.FS).mean(-1).T)             # (60 chunks, 48)
        X, y = np.stack(feats), np.arange(len(feats))
        tr_x, te_x = X[:, :36].reshape(-1, X.shape[-1]), X[:, 40:].reshape(-1, X.shape[-1])
        tr_y, te_y = np.repeat(y, 36), np.repeat(y, X.shape[1] - 40)
        mu, sd = tr_x.mean(0), tr_x.std(0) + 1e-6
        W = torch.zeros(X.shape[-1], len(y), device=DEV, requires_grad=True)
        b = torch.zeros(len(y), device=DEV, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-3)
        xt, yt = torch.tensor((tr_x - mu) / sd, dtype=torch.float32, device=DEV), torch.tensor(tr_y, device=DEV)
        with torch.enable_grad():
            for _ in range(300):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(xt @ W + b, yt).backward()
                opt.step()
        pred = (torch.tensor((te_x - mu) / sd, dtype=torch.float32, device=DEV) @ W + b).argmax(1).cpu().numpy()
        accs.append(float((pred == te_y).mean()))
    return float(np.mean(accs))


def evaluate_arm(args, cfg, te, pool, name):
    net, out, arrays = load_net(args, cfg, name), dict(arm=name, seed=args.seed), {}
    if name != "random_init":
        for mode in MODES:
            att, ign, loud, left, lid = run_mode(net, te, pool, cfg, mode)
            out[mode] = metrics(att, ign)
            arrays.update({f"att_{mode}": att, f"ign_{mode}": ign})
        arrays.update(loud=loud, left=left, listen=lid)
        out["always_left_acc"], out["louder_acc"] = float(left.mean()), float(loud.mean())
    out["probe_trial_acc"] = trial_probe(net, te)
    tag = f"{name}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    (C.RESULT_DIR / f"{tag}_eval.json").write_text(json.dumps(out, indent=1))
    if arrays:
        np.savez(C.RESULT_DIR / f"{tag}_eval.npz", **arrays)
    print(f"[{name}] " + "  ".join(f"{m}: acc {out[m]['acc']:.4f} sdr {out[m]['sdr_att_all']:.2f}" for m in MODES if m in out)
          + f"  probe {out['probe_trial_acc']:.3f}", flush=True)


# ============================================================================ summary
def boot_acc(ok, lid, idx):
    n_l = int(lid.max()) + 1
    s, n = np.bincount(lid, ok.astype(float), n_l), np.bincount(lid, minlength=n_l)
    return s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)


def summarize(args):
    seeds = sorted({int(p.stem.split("_seed")[1].split("_")[0]) for p in C.RESULT_DIR.glob("*_seed*_eval.json")})
    rng = np.random.default_rng(0)
    L = ["# trust_tse: end-to-end vs two-stage vs TRUST-TSE on AASD (2 s windows, stimulus split, known subjects)\n",
         f"seeds with results: {seeds}. Accuracy CI = bootstrap over test listens (pooled over seeds).\n",
         "| arm | seeds | acc | acc 95% CI | SI-SDR att-all (dB) | att-correct (dB) | ign-wrong (dB) | acc EEG-shuffle | acc EEG-zero | probe trial acc |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    res, csv = {}, ["arm,seed,acc,sdr_att_all,sdr_att_correct,sdr_ign_wrong,acc_shuffle,acc_zero,probe"]
    for a in ARMS:
        js = [json.loads((C.RESULT_DIR / f"{a}_seed{s}_eval.json").read_text()) for s in seeds if (C.RESULT_DIR / f"{a}_seed{s}_eval.json").exists()]
        zs = [np.load(C.RESULT_DIR / f"{a}_seed{s}_eval.npz") for s in seeds if (C.RESULT_DIR / f"{a}_seed{s}_eval.npz").exists()]
        if not js:
            continue
        res[a] = (js, zs)
        lid = zs[0]["listen"]
        idx = rng.integers(0, int(lid.max()) + 1, (2000, int(lid.max()) + 1))
        accs = np.mean([boot_acc(z["att_normal"] > z["ign_normal"], z["listen"], idx) for z in zs], 0)
        f = lambda k, m="normal": np.mean([j[m][k] for j in js])
        L.append(f"| {NAMES[a]} | {len(js)} | {f('acc'):.3f} | [{np.percentile(accs, 2.5):.3f}, {np.percentile(accs, 97.5):.3f}] | {f('sdr_att_all'):.2f} | "
                 f"{f('sdr_att_correct'):.2f} | {f('sdr_ign_wrong'):.2f} | {f('acc', 'shuffle'):.3f} | {f('acc', 'zero'):.3f} | "
                 f"{np.mean([j['probe_trial_acc'] for j in js]):.3f} |")
        for j in js:
            csv.append(f"{a},{j['seed']},{j['normal']['acc']:.4f},{j['normal']['sdr_att_all']:.3f},{j['normal']['sdr_att_correct']:.3f},"
                       f"{j['normal']['sdr_ign_wrong']:.3f},{j['shuffle']['acc']:.4f},{j['zero']['acc']:.4f},{j['probe_trial_acc']:.4f}")
    ri = C.RESULT_DIR / f"random_init_seed{seeds[0]}_eval.json" if seeds else None
    if ri is not None and ri.exists():
        L.append(f"| untrained encoder (probe floor) | – | – | – | – | – | – | – | – | {json.loads(ri.read_text())['probe_trial_acc']:.3f} |")
    if "e2e" in res:
        j0 = res["e2e"][0][0]
        L += ["", f"Trivial references: always-left {j0['always_left_acc']:.3f}, pick-the-louder-talker {j0['louder_acc']:.3f}; chance for the probe 0.125.",
              "", "## Paired difference in selection accuracy to A (end-to-end), bootstrap over test listens", "",
              "| arm | mean diff | 95% CI | SI-SDR att-all diff (dB) |", "|---|---|---|---|"]
        za = res["e2e"][1]
        for a in ARMS[1:]:
            if a not in res:
                continue
            zb, lid = res[a][1], za[0]["listen"]
            idx = rng.integers(0, int(lid.max()) + 1, (2000, int(lid.max()) + 1))
            d = np.mean([boot_acc(zb[i]["att_normal"] > zb[i]["ign_normal"], lid, idx) - boot_acc(za[i]["att_normal"] > za[i]["ign_normal"], lid, idx)
                         for i in range(min(len(za), len(zb)))], 0)
            sd = np.mean([zb[i]["att_normal"].mean() - za[i]["att_normal"].mean() for i in range(min(len(za), len(zb)))])
            L.append(f"| {NAMES[a]} | {d.mean():+.3f} | [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | {sd:+.2f} |")
    (C.RESULT_DIR / "summary.md").write_text("\n".join(L) + "\n")
    (C.RESULT_DIR / "summary.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=ARMS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize(args)
    if args.smoke:
        args.subjects, args.tag = ["S1", "S2", "S3"], "smoke"
    cfg = C.Cfg()
    recs = [l for l in D.load_records() if not args.subjects or l["subject"] in args.subjects]
    te = D.make_split(recs)[2]
    pool = D.window_pool(te, cfg, cfg.hop_test_s)
    print(f"test: {len(te)} listens, {len(pool)} windows", flush=True)
    for name in args.arm:
        evaluate_arm(args, cfg, te, pool, name)


if __name__ == "__main__":
    main()
