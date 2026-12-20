"""Evaluate a trained direct EEG flow (EMA weights of best_sisdr.pt by default). Run from the project root.

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main                    # val panels 96 + 256
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main --conditions real none shuffled
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main --continuous --max_listens 24
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main --split test --allow_test   # final only

Windows: 4 s scored after 1 s of real past context (same windows as the legacy panels, Windows(seed=1)).
  real      the listener's own EEG
  none      zero conditioning (c = 0, p = 0)
  shuffled  EEG of another listener of the same stimulus and start, whose attention differs on >= 0.5 s
            (windows without such a partner are skipped in this condition and counted)
Matched vs mismatched: on the samples where the two listeners' attention differs, SI-SDR of the output to the
listener's own attended reference vs to the partner's, for own and partner EEG (same mixture).
Silent windows: the attended reference is never silent here (RMS > -50 dBFS check reported as n_silent).
Continuous: whole 60 s listens in one causal pass (identical to streaming the middle block, see tests), scored
from the window grid's first valid sample (>= 2 s warm-up, after the first marker); switch lag with the baseline's
reference-based rule (metrics.decoded_talker / match_switches: causal 2 s SI-SDR every 0.25 s, 1 s median, 5 s).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..solospeech.frozen import ROOT
from ..solospeech import metrics as M
from .data import Panel, collate, load_data
from .train import Flow, load_configs, to_dev


def partner_of(data, l, s0, min_diff):
    lab = data.label16(l, s0, data.win)
    for o in data.listens:
        if o["mix_file"] != l["mix_file"] or o["idx"] == l["idx"] or o["split"] != l["split"]:
            continue
        lo = data.label16(o, s0, data.win)
        if (lo < 0).any():
            continue
        if (lo != lab).sum() >= min_diff:
            return o
    return None


def describe(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(np.mean(x)) if len(x) else None, median=float(np.median(x)) if len(x) else None)


@torch.no_grad()
def score_panel(flow, model, ds, data, conditions, n_valid, T_valid, bs=8, examples_dir=None):
    rows = []
    min_diff = int(0.5 * data.sr)
    for i in range(0, len(ds), bs):
        idx = list(range(i, min(len(ds), i + bs)))
        items = [ds[j] for j in idx]
        b = to_dev(collate(items), flow.device)
        ref, mix, oth = (b[k][:, -n_valid:].float() for k in ("target", "mix", "other"))
        out = {}
        for cond in conditions:
            if cond == "shuffled":
                parts = []
                for it in items:
                    l = data.listens[int(it["li"])]
                    o = partner_of(data, l, int(it["s0"]), min_diff)
                    parts.append(o)
                if not any(p is not None for p in parts):
                    continue
                bb = collate([ds.c.get(int(it["li"]), int(it["s0"]), eeg_li=(p["idx"] if p else int(it["li"])))
                              for it, p in zip(items, parts)])
                y, _ = flow.predict(to_dev(bb, flow.device), model, T_valid, n_valid)
                out[cond] = (y, parts)
            else:
                y, a = flow.predict(b, model, T_valid, n_valid, eeg="real" if cond == "real" else "none")
                out[cond] = (y, None)
                if cond == "real":
                    a_real = a
        for k, j in enumerate(idx):
            it = items[k]
            l = data.listens[int(it["li"])]
            lab = it["lab16"][-n_valid:].numpy()
            r = dict(i=j, subject=l["subject"], mix_file=l["mix_file"], trial_id=l["trial_id"], li=int(it["li"]),
                     s0=int(it["s0"]), switch=int((lab != lab[0]).any()),
                     sisdr_mix=M.si_sdr_torch(mix[k], ref[k]).item(),
                     silent=int(10 * np.log10(ref[k].pow(2).mean().item() + 1e-12) < -50))
            for cond, (y, parts) in out.items():
                if cond == "shuffled" and parts[k] is None:
                    continue
                s = M.si_sdr_torch(y[k], ref[k]).item()
                r[f"{cond}_sisdr"], r[f"{cond}_sisdri"] = s, s - r["sisdr_mix"]
                r[f"{cond}_correct"] = int(s > M.si_sdr_torch(y[k], oth[k]).item())
                if cond == "shuffled":
                    o = parts[k]
                    lab_o = data.label16(o, int(it["s0"]), data.win)
                    diff = torch.from_numpy(lab_o != lab).to(y.device)
                    x = data.audio[l["mix_file"]][:, int(it["s0"]):int(it["s0"]) + data.win]
                    ref_o = torch.from_numpy(np.where(lab_o == 0, x[0], x[1])).to(y.device).float()
                    yr = out["real"][0][k] if "real" in out else None
                    seg = lambda a, bref: M.si_sdr_torch(a[diff], bref[diff]).item()
                    r["diff_s"] = float(diff.float().sum().item() / data.sr)
                    if yr is not None:
                        r["own_eeg_to_own_ref"], r["own_eeg_to_partner_ref"] = seg(yr, ref[k]), seg(yr, ref_o)
                    r["partner_eeg_to_own_ref"], r["partner_eeg_to_partner_ref"] = seg(y[k], ref[k]), seg(y[k], ref_o)
            rows.append(r)
            if examples_dir is not None and "real" in out and len([q for q in rows if q.get("_ex")]) < 2:
                want = len([q for q in rows if q.get("_ex") and q["switch"] == r["switch"]]) == 0
                if want:
                    r["_ex"] = 1
                    save_example(examples_dir, r, mix[k], ref[k], out["real"][0][k], it, a_real[k], data)
    for r in rows:
        r.pop("_ex", None)
    return rows


def save_example(d, r, mix, ref, y, it, a, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{'switch' if r['switch'] else 'stable'}_{r['subject']}_{r['mix_file'].replace('.wav', '')}_{r['s0'] / data.sr:.1f}s"
    for name, w in (("mixture", mix), ("attended", ref), ("predicted", y)):
        sf.write(d / f"{tag}_{name}.wav", w.cpu().numpy() / max(1e-6, w.abs().max().item()) * 0.9, data.sr)
    T = a.shape[-1]
    feats = it["feats"].numpy()
    haz = 1 / (1 + np.exp(-feats[-(T * 64 // 50):, 65]))
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    t16 = np.arange(len(ref)) / data.sr
    for k, (name, w) in enumerate((("mixture", mix), ("attended", ref), ("predicted", y))):
        ax[k].plot(t16, w.cpu().numpy(), lw=0.3)
        ax[k].set_ylabel(name)
    lab = it["lab16"][-len(ref):].numpy()
    ax[1].plot(t16, lab * ref.abs().max().item(), "r", lw=1, label="label (1 = right)")
    ax[1].legend(loc="upper right", fontsize=7)
    th = np.arange(len(haz)) / 64
    ax[3].plot(th - (th[-1] - t16[-1]), haz)
    ax[3].set_ylabel("P(switch)")
    ta = np.arange(T) / 50
    ax[4].plot(ta - (ta[-1] - t16[-1]), a.float().cpu().numpy())
    ax[4].set_ylabel("memory a_n")
    ax[4].set_xlabel("time in window (s); negative = past context")
    fig.suptitle(f"{tag}: SI-SDR {r['real_sisdr']:.2f} dB (mixture {r['sisdr_mix']:.2f})")
    fig.tight_layout()
    fig.savefig(d / f"{tag}.png", dpi=110)
    plt.close(fig)


def summarize(rows, conditions):
    s = {}
    for cond in conditions:
        key = f"{cond}_sisdr"
        rr = [r for r in rows if key in r]
        if not rr:
            continue
        c = dict(sisdr=describe([r[key] for r in rr]), sisdri=describe([r[f"{cond}_sisdri"] for r in rr]),
                 correct=float(np.mean([r[f"{cond}_correct"] for r in rr])),
                 sisdr_when_correct=describe([r[key] for r in rr if r[f"{cond}_correct"]]),
                 switch=describe([r[key] for r in rr if r["switch"]]),
                 stable=describe([r[key] for r in rr if not r["switch"]]))
        for g in ("subject", "mix_file"):
            by = defaultdict(list)
            for r in rr:
                by[r[g]].append(r[key])
            c[f"per_{g}"] = {k: describe(v) for k, v in sorted(by.items())}
        s[cond] = c
    mm = [r for r in rows if "partner_eeg_to_own_ref" in r and "own_eeg_to_own_ref" in r]
    if mm:
        s["matched_vs_mismatched"] = dict(
            n=len(mm), mean_diff_s=float(np.mean([r["diff_s"] for r in mm])),
            own_eeg_to_own_ref=describe([r["own_eeg_to_own_ref"] for r in mm]),
            own_eeg_to_partner_ref=describe([r["own_eeg_to_partner_ref"] for r in mm]),
            partner_eeg_to_own_ref=describe([r["partner_eeg_to_own_ref"] for r in mm]),
            partner_eeg_to_partner_ref=describe([r["partner_eeg_to_partner_ref"] for r in mm]))
    s["mixture_sisdr"] = describe([r["sisdr_mix"] for r in rows])
    s["n_silent"] = int(sum(r["silent"] for r in rows))
    return s


@torch.no_grad()
def continuous(flow, model, data, split, max_listens):
    rows, sw = [], dict(tp=0, fp=0, fn=0, lat=[])
    grid, warm = data.sr // 2, 2 * data.sr
    for l in data.split(split)[:max_listens]:
        lab = data.label16(l, 0, 60 * data.sr)
        valid = np.flatnonzero(lab >= 0)
        start = max(warm, int(np.ceil(valid[0] / grid) * grid))
        x = torch.from_numpy(data.audio[l["mix_file"]]).to(flow.device).float()
        mix = x[0] + x[1]
        zm = flow.fe.encode(mix[None])
        feats = torch.from_numpy(np.asarray(data.feats[l["idx"]], dtype=np.float32))[None].to(flow.device)
        c, p = flow.fe.condition(feats, zm.shape[-1])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, _ = model.endpoint(flow.fe.chart.norm(zm), c, p)
        y = flow.fe.decode(zm + flow.fe.chart.sigma * v.float(), mix.shape[-1])[0].cpu().numpy()
        xs = x.cpu().numpy()
        att = np.where(lab == 0, xs[0], xs[1])
        seg = slice(start, 60 * data.sr)
        r = dict(subject=l["subject"], mix_file=l["mix_file"], li=l["idx"], start_s=start / data.sr,
                 sisdr=float(M.si_sdr(y[seg], att[seg])), sisdr_mix=float(M.si_sdr((xs[0] + xs[1])[seg], att[seg])))
        r["sisdri"] = r["sisdr"] - r["sisdr_mix"]
        t, d = M.decoded_talker(y[seg], xs[0][seg], xs[1][seg])
        t = t + start / data.sr
        ls = lab[seg]
        true = [(start / data.sr + i / data.sr, int(ls[i])) for i in np.flatnonzero(np.diff(ls) != 0) + 1]
        m = M.match_switches(true, M.switches_of(t, d))
        sw["tp"] += m["tp"]; sw["fp"] += m["fp"]; sw["fn"] += m["fn"]; sw["lat"] += m["latencies"]
        r.update(true_switches=len(true), detected=m["tp"], missed=m["fn"], false_alarms=m["fp"])
        rows.append(r)
    summ = dict(n_listens=len(rows), sisdr=describe([r["sisdr"] for r in rows]),
                sisdri=describe([r["sisdri"] for r in rows]), switches=dict(
                    tp=sw["tp"], missed=sw["fn"], false_alarms=sw["fp"], f1=M.f1(sw["tp"], sw["fp"], sw["fn"]),
                    lag_s=describe(sw["lat"]),
                    rule="causal 2 s SI-SDR vs left/right every 0.25 s, 1 s median filter, hit within 5 s"))
    return rows, summ


def write_csv(rows, path):
    import csv
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("i", "subject", "mix_file", "li", "s0"), k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="main")
    ap.add_argument("--ckpt", default="best_sisdr.pt")
    ap.add_argument("--ckpt_root", default="checkpoints/eeg_diffusion/direct_eeg_flow")
    ap.add_argument("--weights", default="ema", help="ema | model")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--panels", type=int, nargs="+", default=[96, 256])
    ap.add_argument("--conditions", nargs="+", default=["real", "none", "shuffled"])
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--max_listens", type=int, default=144)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test is held out until final model selection: pass --allow_test")
    ck_path = ROOT / a.ckpt_root / a.run_id / a.ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ns = argparse.Namespace(config=None, endpoint_only=False, no_waveform=False, memory=None)
    _, base = load_configs(ns)
    flow = Flow(cfg, base, a.device)
    if ck["frontend"]["conditioner_sha256"] != flow.fe.meta["conditioner_sha256"]:
        raise RuntimeError("conditioner checkpoint differs from training")
    model = flow.ema if a.weights == "ema" else flow.model
    model.load_state_dict(ck[a.weights])
    model.reparameterize()                       # fold train-time branches (no-op without --rep)
    model.eval()
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    out = ROOT / cfg["paths"]["results"] / a.run_id / f"{a.split}_{Path(a.ckpt).stem}_{a.weights}"
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(ckpt=str(ck_path.relative_to(ROOT)), epoch=ck["epoch"], step=ck["step"], weights=a.weights)
    for n in a.panels:
        ds = Panel(data, cfg, a.split, n)
        rows = score_panel(flow, model, ds, data, a.conditions, data.win, ds.c.T_valid,
                           examples_dir=out / "examples" if n == a.panels[0] else None)
        write_csv(rows, out / f"windows_{n}.csv")
        summary[f"panel_{n}"] = summarize(rows, a.conditions)
        s = summary[f"panel_{n}"]
        print(f"panel {n}: " + " | ".join(f"{c} {s[c]['sisdr']['mean']:.2f} dB (correct {s[c]['correct']:.3f})"
                                         for c in a.conditions if c in s), flush=True)
    if a.continuous:
        rows, summary["continuous"] = continuous(flow, model, data, a.split, a.max_listens)
        write_csv(rows, out / "continuous.csv")
        print("continuous:", json.dumps({k: v for k, v in summary["continuous"].items()}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
