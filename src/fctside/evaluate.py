"""Evaluate the trained encoder and export its evidence for switch_tse's Option A test.

    python evaluate.py              # test metrics (normal + mirrored EEG) vs convside -> results/fctside/test_metrics.*
                                    # evidence for all 1080 listens -> cache/fctside/evidence_fctside.npz, then
                                    # cd ../switch_tse && python sidemap.py --evidence ../../cache/fctside/evidence_fctside.npz --tag sidemap_fctside

Metrics on the decision grid (a step every 0.25 s from the last 2 s), balanced over attend-left / attend-right:
    voice matcher   margin = score(left talker) - score(right talker) on the loudness-normalised streams, sign vs the
                    attended talker. Mirrored EEG (hemispheres swapped) must leave it unchanged: a drop means the
                    matcher uses the side, which a mono mixture cannot provide
    ear head        sign of the ear logit per 0.25 s and averaged over the last 2 s; mirrored EEG should flip it
"""
import json

import numpy as np
import torch

import config as C
from data import Store, full_batch, load_listens
from model import FCTSide, decision_targets, decision_times

CONVSIDE_EV = C.ROOT / "cache" / "switch_tse" / "v2" / "evidence_sidemap.npz"   # NODE_V2 convside, same grid


@torch.no_grad()
def run_listens(net, store, listens, device, mirror=False, batch=4):
    net.eval()
    rows = []
    for i in range(0, len(listens), batch):
        chunk = listens[i:i + batch]
        eeg, sp, lab, subj = (torch.from_numpy(v).to(device) for v in full_batch(store, chunk, mirror))
        _, margin, haz, ear = net.evidence(eeg, subj, sp)
        target, valid = decision_targets(lab, margin.shape[1])
        for j in range(len(chunk)):
            rows.append({k: v[j].float().cpu().numpy() for k, v in
                         dict(margin=margin, haz=haz, ear=ear, target=target, valid=valid).items()})
    net.train()
    return rows


def balanced(says_left, rows):
    v = np.concatenate([r["valid"] > 0.5 for r in rows])
    y = np.concatenate([r["target"] for r in rows])[v] > 0.5
    s = np.concatenate(says_left)[v]
    left, right = float(np.mean(s[y])), float(np.mean(~s[~y]))
    return dict(balanced=(left + right) / 2, attend_left=left, attend_right=right)


def metrics(rows):
    ear2 = [np.convolve(r["ear"], np.ones(8) / 8)[:len(r["ear"])] for r in rows]   # causal mean over the last 2 s
    return dict(match=balanced([r["margin"] > 0 for r in rows], rows),
                ear=balanced([r["ear"] < 0 for r in rows], rows),
                ear_2s=balanced([e < 0 for e in ear2], rows))


def load_net(device, path=None):
    ck = torch.load(path or C.CKPT_DIR / "best.pt", map_location="cpu", weights_only=False)
    net = FCTSide(ck["n_subjects"])
    net.load_state_dict(ck["model"])
    print(f"[ckpt] epoch {ck['epoch']}, val matching {100 * ck['best']:.1f} %")
    return net.to(device).eval()


def convside_metrics(listens):
    ev = np.load(CONVSIDE_EV)
    rows = [{k: ev[f"{l['subject']}_t{l['trial']}__{k}"] for k in ("margin", "ear", "target", "valid")} for l in listens]
    return metrics(rows)


def export(net, store, listens, device):
    rows, times, out = run_listens(net, store, listens, device), decision_times(), {}
    for l, r in zip(listens, rows):
        key = f"{l['subject']}_t{l['trial']}"
        out.update({f"{key}__{k}": r[k] for k in ("margin", "haz", "ear", "target", "valid")})
        out[f"{key}__times"] = times
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(C.CACHE_DIR / "evidence_fctside.npz", **out)
    print(f"-> {C.CACHE_DIR / 'evidence_fctside.npz'} ({len(listens)} listens)")


def main():
    device = "cuda"
    listens = load_listens()
    store = Store(listens)
    net = load_net(device)
    test = [l for l in listens if l["split"] == "test"]
    res = dict(fctside=metrics(run_listens(net, store, test, device)),
               fctside_mirrored=metrics(run_listens(net, store, test, device, mirror=True)))
    if CONVSIDE_EV.exists():
        res["convside"] = convside_metrics(test)
    pct = lambda d: f"{100 * d['balanced']:.1f} % (L {100 * d['attend_left']:.1f}, R {100 * d['attend_right']:.1f})"
    names = {"fctside": "fctside (this encoder)", "fctside_mirrored": "fctside, mirrored EEG",
             "convside": "NODE_V2 convside (Option A test)"}
    lines = ["## Side-aware FCTNet-style encoder: test listens (144), decisions every 0.25 s", "",
             "Voice matcher: sign of score(left) - score(right) over the last 2 s on loudness-normalised streams. "
             "Ear head: sign of the ear logit (0.25 s / mean over 2 s). Balanced over attend-left / attend-right.", "",
             "| Encoder | Voice matcher (2 s) | Ear head (0.25 s) | Ear head (2 s mean) |", "|---|---|---|---|"]
    for k, name in names.items():
        if k in res:
            lines.append(f"| {name} | {pct(res[k]['match'])} | {pct(res[k]['ear'])} | {pct(res[k]['ear_2s'])} |")
    lines += ["", "Mirrored EEG: the matcher should stay the same (it must not use the side); the ear head should "
                  "flip below 50 %."]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.OUT_DIR / "test_metrics.json", "w") as f:
        json.dump(res, f, indent=1)
    text = "\n".join(lines)
    (C.OUT_DIR / "test_metrics.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    export(net, store, listens, device)


if __name__ == "__main__":
    main()
