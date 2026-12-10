"""Evaluate on whole 60 s listens (spec section 10).

    python evaluate.py                              # test split, generative output + discriminative-only variant
    python evaluate.py --oracle_gate                # also the generator driven by the true attention (upper bound)
    python evaluate.py --split val --max_listens 2 --tag smoke      # quick check

Per listen (subject x EEG trial): separate the 60 s mono mixture, embed mixture + candidates with the frozen SSL
encoder, run the EEG branch over the whole trial (EEG zero-padded before 0 s and after 60 s), MC-dropout u(t),
then generate in 4 s windows every 2 s (semantic tokens -> flow matching), overlap-add the latents (Hann) and
decode once with DAC. Scored from the first marker on, against the exactly attended talker.

Outputs (results/gen_switch_tse/<split>_<tag>/):
    listens.csv     one row per listen and variant: SI-SDR / SI-SDRi / STOI over the scored span, speaker similarity
                    to the attended vs the unattended talker (ECAPA, 2 s windows every 1 s) and the wrong-speaker
                    leakage rate, each overall / steady / near a switch (+-2 s); gate accuracy (steady / near),
                    Sw-F1, switch latency, gate flips per minute, mean MC-dropout uncertainty
    segments.csv    SI-SDR(i) per true attention segment (>= 1 s)
    summary.json    means over listens per variant
    wav/            the first 3 listens: mixture, output per variant, attended reference
Variants: gen (the model), disc (gate applied to the separator waveforms: the discriminative-only variant of the
spec's baselines row), gen_oracle (--oracle_gate), mix (the unprocessed mixture, a floor).
Not included: CER/WER (no Mandarin ASR is installed offline) and DNSMOS (its language coverage; see
src/flowtse/metrics.py for a port that can be added).
"""
import argparse
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

import config as C
from data import AUD_PER_EEG, Audio, load_listens, split_stimuli
from frontend import si_sdr
from gate import mc_uncertainty
from model import Frozen, System, assign, restore, separate


def ecapa(device):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=C.ECAPA_SOURCE, savedir=str(C.CACHE_DIR / "ecapa"),
                                          run_opts={"device": device})


@torch.no_grad()
def embed(model, wav, starts, n):
    """(N,) 16 kHz -> (len(starts), 192) unit-norm ECAPA embeddings of windows [s, s + n)."""
    x = torch.stack([wav[s:s + n] for s in starts])
    return F.normalize(model.encode_batch(x).squeeze(1), dim=-1)


def ola_latents(lat, starts, T, W):
    """(n_win, W, D) windows at frame starts -> (T, D), Hann-weighted overlap-add."""
    w = torch.hann_window(W + 2, periodic=False, device=lat.device)[1:-1]
    out = torch.zeros(T, lat.shape[-1], device=lat.device)
    den = torch.zeros(T, 1, device=lat.device)
    for x, s in zip(lat, starts):
        out[s:s + W] += w[:, None] * x
        den[s:s + W] += w[:, None]
    return out / den.clamp_min(1e-6)


@torch.no_grad()
def generate(system, fz, gate, f1, f2, fm, gen=None):
    """gate (T,), f1 / f2 / fm (T, SSL_DIM) of the generator's layer mix -> waveform (TRIAL_WAV,)."""
    T, W, hop = f1.shape[0], int(C.GEN_WIN_S * C.FS), int(C.EVAL_HOP_S * C.FS)
    starts = list(range(0, T - W + 1, hop))
    if starts[-1] != T - W:
        starts.append(T - W)
    cond = gate[:, None] * f1 + (1 - gate[:, None]) * f2
    cw = torch.stack([cond[s:s + W] for s in starts])
    mw = torch.stack([fm[s:s + W] for s in starts])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cw.is_cuda):
        q = system.sem.sample(cw, mw, generator=gen)
        lat = system.ac.sample(q, cw, mw, generator=gen).float()
    z = fz.norm.inverse(ola_latents(lat, starts, T, W)[None])
    return fz.dac.decode(z, T * C.HOP)[0]


def switch_metrics(dec, lab, fs):
    """Hard decisions dec (T,) in {0, 1} vs labels lab (T,) (same coding, -1 unknown) -> Sw-F1, latency, flips."""
    known = np.flatnonzero(lab >= 0)
    if len(known) < 2:
        return dict(sw_f1=np.nan, sw_latency=np.nan, flips_per_min=np.nan)
    seg = slice(known[0], known[-1] + 1)
    d, l = dec[seg], lab[seg]
    true = np.flatnonzero((l[1:] != l[:-1]) & (l[1:] >= 0) & (l[:-1] >= 0)) + 1
    pred = np.flatnonzero(d[1:] != d[:-1]) + 1
    tol, used, lat = C.SWITCH_TOL_S * fs, set(), []
    for t in true:
        cand = [p for p in pred if t <= p <= t + tol and p not in used and d[p] == l[t]]
        if cand:
            used.add(cand[0])
            lat.append((cand[0] - t) / fs)
    tp = len(lat)
    prec, rec = tp / max(len(pred), 1), tp / max(len(true), 1)
    return dict(sw_f1=100 * 2 * prec * rec / max(prec + rec, 1e-9), sw_latency=float(np.mean(lat)) if lat else np.nan,
                flips_per_min=len(pred) / (len(d) / fs / 60))


def stoi(ref, est):
    from pystoi import stoi as _stoi
    try:
        return float(_stoi(ref, est, C.METRIC_SR, extended=False))
    except Exception:
        return float("nan")


def score(name, est, att, itf, mix, lab_s, near_s, spk, emb_att, emb_itf, starts_s, win_n, rows_seg, key):
    """All waveform metrics of one variant. est / att / itf / mix (N,) 16 kHz torch; lab_s (N,) side per sample."""
    known = np.flatnonzero(lab_s >= 0)
    a, b = known[0], known[-1] + 1
    rs = lambda x: torchaudio.functional.resample(x[a:b].float().cpu(), C.SR, C.METRIC_SR)
    e8, t8, m8 = rs(est), rs(att), rs(mix)
    r = dict(variant=name, si_sdr=si_sdr(e8, t8).item(), si_sdr_mix=si_sdr(m8, t8).item())
    r["si_sdr_i"] = r["si_sdr"] - r["si_sdr_mix"]
    r["stoi"] = stoi(t8.numpy(), e8.numpy())
    e = embed(spk, est, starts_s, win_n)
    s_att, s_itf = (e * emb_att).sum(-1).cpu().numpy(), (e * emb_itf).sum(-1).cpu().numpy()
    for part, m in (("", np.ones_like(near_s)), ("_steady", ~near_s), ("_near", near_s)):
        r[f"spk_sim{part}"] = float(s_att[m].mean()) if m.any() else np.nan
        r[f"leak{part}"] = float((s_itf[m] > s_att[m]).mean()) if m.any() else np.nan
    # per attention segment
    side = lab_s
    bounds = np.flatnonzero(np.diff(side) != 0) + 1
    for s, t in zip(np.r_[0, bounds], np.r_[bounds, len(side)]):
        if side[s] < 0 or (t - s) < C.MIN_SEG_S * C.SR:
            continue
        rows_seg.append(dict(key, variant=name, start_s=s / C.SR, dur_s=(t - s) / C.SR, side=int(side[s]),
                             si_sdr=si_sdr(est[s:t], att[s:t]).item(),
                             si_sdr_i=(si_sdr(est[s:t], att[s:t]) - si_sdr(mix[s:t], att[s:t])).item()))
    return r


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max_listens", type=int)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--oracle_gate", action="store_true")
    ap.add_argument("--n_wav", type=int, default=3)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(C.SEED)
    gen = torch.Generator(device=device).manual_seed(C.SEED)

    listens = [l for l in load_listens() if l["split"] == args.split]
    listens = listens[:args.max_listens] if args.max_listens else listens
    audio = Audio(split_stimuli(listens, args.split))
    system = System(load_node=True).to(device).eval()
    restore(system, 3)
    fz, spk = Frozen(device), ecapa(device)
    out_dir = C.OUT_DIR / f"{args.split}_{args.tag}"
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)

    pre = int((C.EEG_WARMUP_S + C.ALIGN_D_S) * C.EEG_FS)
    post = int(C.ALIGN_D_S * C.EEG_FS)
    T, N = C.TRIAL_WAV // C.HOP, C.TRIAL_WAV
    win_n, hop_n = 2 * C.SR, C.SR
    eeg_cache, rows, rows_seg = {}, [], []
    for i, l in enumerate(listens):
        key = dict(subject=l["subject"], trial=l["trial"], trial_id=l["trial_id"], mix_file=l["mix_file"])
        if l["subject"] not in eeg_cache:
            eeg_cache[l["subject"]] = np.load(C.NODE_CACHE / f"eeg_{l['subject']}.npy", mmap_mode="r")
        eeg = np.pad(eeg_cache[l["subject"]][l["trial"]].astype(np.float32), ((0, 0), (pre, post)))
        eeg = torch.from_numpy(eeg)[None].to(device)
        subj = torch.tensor([int(l["subject"][1:]) - 1], device=device)
        lr = torch.from_numpy(audio.get(l["mix_file"], 0, N)).to(device)
        left, right = lr[0], lr[1]
        mix = left + right

        s = separate(system, mix[None])[0]
        slot0_right = bool(assign(s[None], left[None], right[None])[0])
        hs = fz.ssl(torch.stack([mix, s[0], s[1]]))
        f1e, f2e = system.mix_eeg(hs[:, 1:2]), system.mix_eeg(hs[:, 2:3])
        out = system.gate(eeg, subj, f1e, f2e)
        u, _ = mc_uncertainty(system.gate, eeg, subj, f1e, f2e)
        g = out["g"][0]
        fm, f1, f2 = (system.mix_gen(hs[:, j:j + 1])[0] for j in range(3))

        # labels: 50 Hz (frame centres) and per sample; y = 1 where candidate 1 (output 0) is attended
        lab50 = l["labels"][(C.HOP * np.arange(T) + C.HOP // 2) // AUD_PER_EEG].astype(np.int64)
        lab_s = np.repeat(l["labels"], AUD_PER_EEG)[:N]
        y = np.where(lab50 >= 0, ((lab50 == 1) == slot0_right).astype(np.int64), -1)
        side_s = torch.from_numpy(lab_s).to(device)
        att = torch.where(side_s == 1, right, left)
        itf = torch.where(side_s == 1, left, right)

        # switch neighbourhoods and gate scores
        sw_t = np.flatnonzero((lab50[1:] != lab50[:-1]) & (lab50[1:] >= 0) & (lab50[:-1] >= 0)) + 1
        near50 = np.zeros(T, bool)
        for t in sw_t:
            near50[max(0, t - int(C.NEAR_SWITCH_S * C.FS)):t + int(C.NEAR_SWITCH_S * C.FS)] = True
        gn, known = g.float().cpu().numpy(), y >= 0
        dec = (gn > 0.5).astype(np.int64)
        gate_row = dict(gate_acc=float((dec == y)[known].mean()),
                        gate_acc_steady=float((dec == y)[known & ~near50].mean()),
                        gate_acc_near=float((dec == y)[known & near50].mean()) if (known & near50).any() else np.nan,
                        u_mean=float(u[0][known].mean().item()), **switch_metrics(dec, y, C.FS))

        # speaker-similarity windows over the scored span
        first, last_ = np.flatnonzero(lab_s >= 0)[[0, -1]]
        starts_s = np.arange(first, last_ - win_n + 1, hop_n)
        centres50 = (starts_s + win_n // 2) // C.HOP
        near_s = near50[centres50]
        win_side = lab_s[starts_s + win_n // 2]
        e_l, e_r = embed(spk, left, starts_s, win_n), embed(spk, right, starts_s, win_n)
        ws = torch.from_numpy(win_side == 1).to(device)[:, None]
        emb_att, emb_itf = torch.where(ws, e_r, e_l), torch.where(ws, e_l, e_r)

        g16 = F.interpolate(g[None, None].float(), size=N, mode="linear", align_corners=False)[0, 0]
        variants = dict(gen=generate(system, fz, g.float(), f1, f2, fm, gen), disc=g16 * s[0] + (1 - g16) * s[1],
                        mix=mix)
        if args.oracle_gate:
            g_or = torch.from_numpy(np.where(y >= 0, y, 0.5).astype(np.float32)).to(device)
            variants["gen_oracle"] = generate(system, fz, g_or, f1, f2, fm, gen)
        for name, est in variants.items():
            r = score(name, est, att, itf, mix, lab_s, near_s, spk, emb_att, emb_itf, starts_s, win_n, rows_seg, key)
            rows.append(dict(key, **r, **(gate_row if name in ("gen", "disc") else {})))
        if i < args.n_wav:
            tag = f"{l['subject']}_t{l['trial']}"
            for name, x in dict(variants, attended=att).items():
                sf.write(out_dir / "wav" / f"{tag}_{name}.wav", x.float().cpu().numpy(), C.SR)
        gr = rows[-len(variants)]
        print(f"[{i + 1}/{len(listens)}] {l['subject']} t{l['trial']}: gen SI-SDRi {gr['si_sdr_i']:+.2f} dB, "
              f"spk-sim {gr['spk_sim']:.3f}, leak {gr['leak']:.2f} | gate acc {gate_row['gate_acc']:.3f} "
              f"Sw-F1 {gate_row['sw_f1']:.1f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "listens.csv", index=False)
    pd.DataFrame(rows_seg).to_csv(out_dir / "segments.csv", index=False)
    summary = {v: d.drop(columns=list(key)).select_dtypes("number").mean().to_dict() for v, d in df.groupby("variant")}
    summary["n_listens"] = len(listens)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
