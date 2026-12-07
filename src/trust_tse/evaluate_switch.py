"""Switch analysis (NEW, separate from the trained pipeline): how fast does each arm follow an attention switch?

    $PY evaluate_switch.py --arm e2e two_none two_cw --seed 42      # inference only, run AFTER training has finished
    results -> results/trust_tse/switch_analysis.md and switch_<arm>_seed<k>.npz

A causal 2 s window ENDS at time t (hop 0.5 s, every window of every test listen, purity ignored). The target is the talker
attended at t (the state at the window end); "correct" = SI-SDR(est, talker attended at t) > SI-SDR(est, other talker).
tau = time since the last attention marker (segment start). A window of 2 s that ends tau after a switch holds tau seconds of the new
talker, so a model that just reads the window should be wrong for tau < ~1 s and right afterwards, delayed by the EEG response.
Accuracy per tau bin, with the EEG-shuffle control (EEG from >= 28 s away, expected ~50 %), shows the recovery curve.
"""
import argparse

import numpy as np
import torch

import config as C
import data as D
import model as M
from evaluate import load_net
from train import DEV, amp, eval_loader, to_dev

BINS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]


def switch_pool(listens, cfg, hop_s=0.5):
    """[(listen idx, start, attended-left-at-window-end, purity)] + tau (s since the last marker) for every window."""
    W, hop, pool, tau = cfg.win, int(round(hop_s * C.FS)), [], []
    for i, l in enumerate(listens):
        marks = np.array([e[0] for e in l["events"]])
        for s in range(max(l["t0"], l["offset"]), C.TRIAL - W + 1, hop):
            end = s + W - 1
            left = int(l["cs"][end + 1] - l["cs"][end] > 0.5)               # state at the window end
            pool.append((i, s, left, 1.0))
            tau.append((end - marks[marks <= end].max()) / C.FS)
    return pool, np.array(tau)


@torch.no_grad()
def score(net, te, pool, cfg, mode):
    ok, lid = [], []
    for b in eval_loader(D.Windows(te, pool, cfg, eeg_mode=mode), cfg, 32):
        b = to_dev(b)
        with amp():
            est, _ = net(b["mix"], b["eeg"])
        ok.append((M.si_sdr(est, b["s_att"]) > M.si_sdr(est, b["s_ign"])).cpu()), lid.append(b["listen"].cpu())
    return torch.cat(ok).numpy(), torch.cat(lid).numpy()


def table(ok, lid, tau, rng, B=1000):
    n_l = int(lid.max()) + 1
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (tau >= lo) & (tau < hi)
        s, n = np.bincount(lid[m], ok[m].astype(float), n_l), np.bincount(lid[m], minlength=n_l)
        idx = rng.integers(0, n_l, (B, n_l))
        boot = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        rows.append((lo, hi, int(m.sum()), float(ok[m].mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=["e2e", "two_none", "two_cw"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--subjects", nargs="*")
    args = ap.parse_args()
    cfg, rng = C.Cfg(), np.random.default_rng(0)
    recs = [l for l in D.load_records() if not args.subjects or l["subject"] in args.subjects]
    te = D.make_split(recs)[2]
    pool, tau = switch_pool(te, cfg)
    print(f"{len(te)} test listens, {len(pool)} causal windows (hop 0.5 s)", flush=True)
    L = ["# Switch analysis: accuracy of the extracted talker vs time since the last attention marker (causal 2 s windows, test set)\n",
         "tau = seconds between the last marker and the END of the window; EEG-shuffle = EEG of the same trial >= 28 s away (control).\n"]
    for name in args.arm:
        net = load_net(args, cfg, name)
        res = {m: score(net, te, pool, cfg, m) for m in ("normal", "shuffle")}
        np.savez(C.RESULT_DIR / f"switch_{name}_seed{args.seed}.npz", tau=tau, **{f"ok_{m}": r[0] for m, r in res.items()}, listen=res["normal"][1])
        tb = {m: table(res[m][0], res[m][1], tau, rng) for m in res}
        L += [f"## {name}  (overall acc {res['normal'][0].mean():.3f}; shuffle {res['shuffle'][0].mean():.3f})\n",
              "| tau (s) | windows | acc | 95% CI | acc (EEG shuffle) |", "|---|---|---|---|---|"]
        for (lo, hi, n, a, c0, c1), (_, _, _, a2, _, _) in zip(tb["normal"], tb["shuffle"]):
            L.append(f"| {lo:g} - {'inf' if hi > 1e8 else f'{hi:g}'} | {n} | {a:.3f} | [{c0:.3f}, {c1:.3f}] | {a2:.3f} |")
        L.append("")
        print("\n".join(L[-(len(BINS) + 4):]), flush=True)
    (C.RESULT_DIR / "switch_analysis.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
