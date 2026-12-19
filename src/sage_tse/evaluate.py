"""Test the SAGE reference on whole 60 s test trials (paper split: 6 random trials per subject, 108 in all).

    python evaluate.py [--ckpt stage3_best.pt] [--split test] [--max_trials N] [--no_stoi]

Per trial: Conv-TasNet on the whole mixture; the EEG gate on 4 s windows every 2 s (MC-dropout mean of MC_EVAL
passes, overlap-averaged); s_hat = g s1 + (1 - g) s2. Target = the attended talker per sample (left / right channel
of the stimulus, switching at the 179/184 markers); everything before the first marker is excluded.

Metrics (8 kHz): SI-SDR / SI-SDRi on 4 s windows (hop 2 s, fully labelled) and on the whole labelled trial, STOI,
ACC = per-sample accuracy of the gate (g > 0.5 = left), switch detection from the peaks of p_sw (F1, +-2 s),
ASL = time from a true switch until the gate's side first matches the new side. Reference rows: the mixture, the
separator with the true gate (oracle selection), and each separated stream against its own talker.
-> results/sage_tse/<split>_<ckpt>/{trials.csv, summary.json}
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

import config as C
import data
from model import SAGE, mc_gate, si_sdr, to_audio_rate


def windows_sisdr(est, ref, mix, valid):
    """4 s windows, hop 2 s, fully labelled -> lists of SI-SDR and SI-SDRi."""
    W, H = data.A_WIN, int(C.HOP_S * C.SR)
    out, outi = [], []
    for a in range(0, len(ref) - W + 1, H):
        if valid[a:a + W].min() < 1:
            continue
        e, r, m = (torch.from_numpy(x[a:a + W]) for x in (est, ref, mix))
        s = si_sdr(e, r).item()
        out.append(s)
        outi.append(s - si_sdr(m, r).item())
    return out, outi


@torch.no_grad()
def predict_gate(model, eeg, dev):
    """(62, 7680) -> gate, p_sw (7680,) at EEG rate, overlap-averaged over 4 s windows every 2 s."""
    starts = list(range(0, C.TRIAL_SAMPLES - data.WIN + 1, data.HOP))
    x = torch.from_numpy(np.stack([eeg[:, s:s + data.WIN] for s in starts]).astype(np.float32)).to(dev)
    g, _ = mc_gate(model.eeg, x, C.MC_EVAL)
    p = model.eeg(x)["p_switch"]
    gs, ps, n = (np.zeros(C.TRIAL_SAMPLES) for _ in range(3))
    for i, s in enumerate(starts):
        gs[s:s + data.WIN] += g[i, 0].cpu().numpy()
        ps[s:s + data.WIN] += p[i, 0].cpu().numpy()
        n[s:s + data.WIN] += 1
    return gs / n, ps / n


def switch_detection(p_sw, true_sw, valid, tol_s=2.0):
    det, _ = find_peaks(p_sw * valid, height=C.PEAK_TH, distance=C.EEG_FS)
    free, tp, tol = set(det.tolist()), 0, tol_s * C.EEG_FS
    for s in true_sw:
        c = [d for d in free if abs(d - s) <= tol]
        if c:
            free.remove(min(c, key=lambda d: abs(d - s)))
            tp += 1
    return tp, len(det), len(true_sw)


def gate_latency(gate, side, switches):
    """Per true switch: seconds until (gate > 0.5) first equals the new side before the next switch, else None."""
    out, ends = [], list(switches[1:]) + [len(gate)]
    for s, e in zip(switches, ends):
        hit = np.flatnonzero((gate[s:e] > 0.5) == (side[s] > 0.5))
        out.append(hit[0] / C.EEG_FS if hit.size else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="stage3_best.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max_trials", type=int, default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--mirror", action="store_true", help="swap left/right electrodes of the test EEG (lateralisation probe)")
    ap.add_argument("--no_stoi", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = SAGE().to(dev).eval()
    ck = torch.load(C.CKPT_DIR / a.ckpt, map_location="cpu")
    missing = model.load_state_dict(ck["model"], strict=False)
    print(f"[ckpt] {a.ckpt}: epoch {ck.get('epoch')}, val SI-SDR {ck.get('val_sisdr', float('nan')):+.2f} dB"
          + (f"; not in checkpoint: {len(missing.missing_keys)} tensors (EEG side untrained)" if missing.missing_keys else ""))
    if not a.no_stoi:
        from pystoi import stoi

    MIRROR = np.load(C.ROOT / "cache" / "sage_tse" / "mirror_perm.npy")
    D = data.load_all(a.subjects)
    refs = D["split"][a.split][:a.max_trials]
    rows, win, wini, win_or, tp, ndet, ntrue, lat, ok, nv = [], [], [], [], 0, 0, 0, [], 0, 0
    acc_side = {0: [0, 0], 1: [0, 0]}
    for k, (si, t) in enumerate(refs):
        gate_t, valid, _, switches = D["labels"][si][t]
        src = D["audio"][D["stim"][si][t]]
        mix = src.sum(0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            est = model.sep(torch.from_numpy(mix)[None].to(dev))
        est = est.float()[0].cpu()
        x = D["eeg"][si][t].astype(np.float32)
        if a.mirror:
            x = x[MIRROR]
        g, p = predict_gate(model, x, dev)
        n = mix.shape[0]
        ga = to_audio_rate(torch.from_numpy(g)[None, None].float(), n)[0].numpy()
        side_a = to_audio_rate(torch.from_numpy(gate_t)[None, None], n, "nearest")[0].numpy()
        va = to_audio_rate(torch.from_numpy(valid)[None, None], n, "nearest")[0].numpy()
        s1, s2 = est[0].numpy(), est[1].numpy()
        s_hat = ga * s1 + (1 - ga) * s2
        s_or = np.where(side_a > 0.5, s1, s2)
        target = np.where(side_a > 0.5, src[0], src[1])
        m = va > 0
        ev = lambda x: si_sdr(torch.from_numpy(x[m]), torch.from_numpy(target[m])).item()
        r = dict(subject=D["subjects"][si], trial=t + 1, stim=D["stim"][si][t],
                 sisdr=ev(s_hat), sisdr_mix=ev(mix), sisdr_oracle=ev(s_or),
                 sep_left=si_sdr(torch.from_numpy(s1), torch.from_numpy(src[0])).item(),
                 sep_right=si_sdr(torch.from_numpy(s2), torch.from_numpy(src[1])).item())
        if not a.no_stoi:
            r.update(stoi=stoi(target[m], s_hat[m], C.SR), stoi_mix=stoi(target[m], mix[m], C.SR),
                     stoi_oracle=stoi(target[m], s_or[m], C.SR))
        w, wi = windows_sisdr(s_hat, target, mix, va)
        win += w
        wini += wi
        win_or += windows_sisdr(s_or, target, mix, va)[0]
        ve = valid > 0
        right = (g > 0.5) == (gate_t > 0.5)
        r["acc"] = float(right[ve].mean())
        ok += int(right[ve].sum())
        nv += int(ve.sum())
        for side in (0, 1):
            sel = ve & ((gate_t > 0.5) == bool(side))
            acc_side[side][0] += int(right[sel].sum())
            acc_side[side][1] += int(sel.sum())
        a_, b_, c_ = switch_detection(p, switches, valid)
        tp, ndet, ntrue = tp + a_, ndet + b_, ntrue + c_
        lat += gate_latency(g, gate_t, switches)
        rows.append(r)
        print(f"  [{k + 1}/{len(refs)}] {r['subject']} trial {r['trial']}: SI-SDR {r['sisdr']:+.2f} dB "
              f"(mix {r['sisdr_mix']:+.2f}, oracle gate {r['sisdr_oracle']:+.2f}), ACC {r['acc']:.1%}", flush=True)

    df = pd.DataFrame(rows)
    prec, rec = tp / max(ndet, 1), tp / max(ntrue, 1)
    found = [x for x in lat if x is not None]
    summ = dict(
        ckpt=a.ckpt, split=a.split, n_trials=len(df), n_windows=len(win),
        window_sisdr=float(np.mean(win)), window_sisdri=float(np.mean(wini)), window_sisdr_oracle_gate=float(np.mean(win_or)),
        trial_sisdr=float(df.sisdr.mean()), trial_sisdr_mix=float(df.sisdr_mix.mean()),
        trial_sisdri=float((df.sisdr - df.sisdr_mix).mean()), trial_sisdr_oracle_gate=float(df.sisdr_oracle.mean()),
        separator_sisdr_left=float(df.sep_left.mean()), separator_sisdr_right=float(df.sep_right.mean()),
        acc=ok / max(nv, 1), acc_attend_left=acc_side[1][0] / max(acc_side[1][1], 1),
        acc_attend_right=acc_side[0][0] / max(acc_side[0][1], 1),
        switch_precision=prec, switch_recall=rec, switch_f1=2 * prec * rec / max(prec + rec, 1e-12),
        switches_detected_per_trial=ndet / len(df), switches_true_per_trial=ntrue / len(df),
        asl_s=float(np.mean(found)) if found else float("nan"), asl_missed=1 - len(found) / max(len(lat), 1))
    if not a.no_stoi:
        summ.update(stoi=float(df.stoi.mean()), stoi_mix=float(df.stoi_mix.mean()), stoi_oracle_gate=float(df.stoi_oracle.mean()))
    out = C.RESULTS_DIR / f"{a.split}_{a.ckpt.replace('.pt', '')}{'_mirror' if a.mirror else ''}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
