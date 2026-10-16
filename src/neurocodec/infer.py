"""Run a checkpoint over whole 60 s trials and write the extracted speech.

    python infer.py S1                # every trial of S1
    python infer.py S1 0 5 12         # selected trials (index within the subject's session)
    python infer.py S1 0 --ckpt ../../checkpoints/neurocodec/epoch010.pt

Runs the model over a trial with a sliding window, overlap-adds the output into a full waveform,
writes .wav files and a figure with (a) the extracted spectrogram, (b) the true attention timeline
against the model's own attended-ear posterior, and (c) per-window SI-SDR, so switch-related
drops are visible. Metrics are split into windows that contain a switch and windows that do not.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

import config as C
import data as ND
from codec import FrozenDAC, si_sdr, stoi_batch
from dataset_io import attention_gains, window_starts
from model import load_model


class Extractor:
    """Frozen DAC + trained NeuroCodec: (mixture, EEG) windows -> attended speech."""

    def __init__(self, ckpt=None, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.codec = FrozenDAC(self.dev)
        self.model = load_model(ckpt, self.dev)

    @torch.no_grad()
    def __call__(self, mix, eeg, subj):
        """mix (B, AUD_WIN), eeg (B, ch, EEG_WIN) -> waveform (B, AUD_WIN), p(right ear) (B, LAT_WIN)"""
        mix = torch.as_tensor(mix, device=self.dev)
        eeg = torch.as_tensor(eeg, device=self.dev)
        s = torch.full((len(mix),), subj, device=self.dev) if C.SUBJECT_FILM else None
        out = self.model(self.codec.encode(mix), eeg, s)
        wav, _ = self.codec.decode(out["z"], length=mix.shape[-1])
        p = torch.softmax(out["state_logits"], -1)[..., 1] if out["state_logits"] is not None else None
        return wav.float().cpu().numpy(), None if p is None else p.float().cpu().numpy()


def si_sdr_np(est, ref):
    e = torch.from_numpy(np.asarray(est, np.float32))[None]
    r = torch.from_numpy(np.asarray(ref, np.float32))[None]
    return float(si_sdr(e, r)[0])


def reconstruct(ext, rec, batch=4):
    """Sliding-window inference over one whole trial -> (out, mix, ref, other, posterior, windows).

    ref is the attended talker (cross-faded at switches), other the ignored one.
    """
    eeg = np.load(C.EEG_CACHE / rec["eeg"], mmap_mode="r")
    spk = np.load(C.EEG_CACHE / rec["spk"], mmap_mode="r")
    aud = np.load(C.AUDIO_CACHE / f"{rec['audio']}.npy", mmap_mode="r")
    sr, n = rec["sr"], min(rec["n_audio"], int(rec["n_eeg"] / C.EEG_FS * rec["sr"]))
    mix = np.array(aud[0, :n], np.float32)
    g0, g1 = attention_gains(np.array(spk), n, sr)
    s0, s1 = np.array(aud[1, :n], np.float32), np.array(aud[2, :n], np.float32)
    ref, other = g0 * s0 + g1 * s1, g1 * s0 + g0 * s1

    starts = window_starts(rec["n_eeg"])
    out = np.zeros(n + C.AUD_WIN, np.float32)
    wsum = np.zeros_like(out)
    hann = np.hanning(C.AUD_WIN).astype(np.float32) + 1e-3
    post = np.full(len(starts) * C.LAT_WIN, np.nan, np.float32)
    pw = np.zeros_like(post)
    win = []

    for b in range(0, len(starts), batch):
        idx = starts[b:b + batch]
        E = np.stack([np.array(eeg[:, s:s + C.EEG_WIN], np.float32) for s in idx])
        A = np.zeros((len(idx), C.AUD_WIN), np.float32)
        for j, s in enumerate(idx):
            a0 = int(round(s / C.EEG_FS * sr))
            seg = mix[a0:a0 + C.AUD_WIN]
            A[j, :len(seg)] = seg
        y, p = ext(A, E, rec["subject_idx"])
        for j, s in enumerate(idx):
            a0 = int(round(s / C.EEG_FS * sr))
            out[a0:a0 + C.AUD_WIN] += y[j] * hann
            wsum[a0:a0 + C.AUD_WIN] += hann
            seg = np.array(spk[s:s + C.EEG_WIN])
            f0, f1 = (seg == 0).mean(), (seg == 1).mean()
            win.append({"t0": s / C.EEG_FS, "has_switch": bool(min(f0, f1) > 0.05),
                        "label": -1 if f0 + f1 == 0 else int(f1 > f0)})
            if p is not None:                               # posterior on a common time axis
                k0 = int(s / C.EEG_FS * C.CODEC_RATE)
                sl = slice(k0, k0 + C.LAT_WIN)
                cur = np.nan_to_num(post[sl])
                post[sl] = cur + p[j][:len(cur)]
                pw[sl] += 1
    out = out[:n] / np.maximum(wsum[:n], 1e-6)
    nc = int(n / sr * C.CODEC_RATE)
    post = np.where(pw[:nc] > 0, post[:nc] / np.maximum(pw[:nc], 1), np.nan)
    return out, mix, ref, other, post, win


def trial_metrics(rec, out, mix, ref, other, win):
    """Per-window SI-SDR rows (has_switch, t0, out, mixture, out-vs-ignored) and their summary."""
    sr, aw = rec["sr"], C.AUD_WIN
    rows = []
    for w in win:
        a0 = int(w["t0"] * sr)
        if w["label"] < 0 or a0 + aw > len(ref) or np.abs(ref[a0:a0 + aw]).max() < 1e-5:
            continue
        sl = slice(a0, a0 + aw)
        rows.append((w["has_switch"], w["t0"], si_sdr_np(out[sl], ref[sl]),
                     si_sdr_np(mix[sl], ref[sl]), si_sdr_np(out[sl], other[sl])))
    m = {}
    for name, flag in (("stable", False), ("switch", True)):
        r = [x for x in rows if x[0] == flag]
        if r:
            m[name] = {"n": len(r),
                       "si_sdr_out": round(float(np.mean([x[2] for x in r])), 2),
                       "si_sdr_mixture": round(float(np.mean([x[3] for x in r])), 2),
                       "si_sdr_i": round(float(np.mean([x[2] - x[3] for x in r])), 2)}
    if rows:
        m["picks_attended"] = round(float(np.mean([x[2] > x[4] for x in rows])), 3)
    to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x))[None]
    m["stoi"] = round(stoi_batch(to_t(out), to_t(ref), sr, max_items=1), 3)
    m["estoi"] = round(stoi_batch(to_t(out), to_t(ref), sr, extended=True, max_items=1), 3)
    m["switch_times"] = rec["switch_times"]
    return rows, m


def save_trial(rec, out, mix, ref, post, rows, out_dir, tag, title=None, extras=True):
    """Write <tag>_extracted.wav (+ reference / mixture when extras) and the <tag>.png figure."""
    sr = rec["sr"]
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = lambda x: x / max(np.abs(x).max(), 1e-6) * 0.95
    sf.write(str(out_dir / f"{tag}_extracted.wav"), norm(out), sr)
    if extras:
        sf.write(str(out_dir / f"{tag}_reference_attended.wav"), norm(ref), sr)
        sf.write(str(out_dir / f"{tag}_mixture.wav"), norm(mix), sr)

    fig, ax = plt.subplots(3, 1, figsize=(13, 7), sharex=True,
                           gridspec_kw={"height_ratios": [4, 1.3, 1.6]})
    ax[0].specgram(norm(out), NFFT=512, Fs=sr, noverlap=256, cmap="magma")
    ax[0].set_ylabel("Hz")
    ax[0].set_title(title or f"{tag}: extracted (attended speaker follows the 179/184 markers)")

    t_eeg = np.arange(rec["n_eeg"]) / C.EEG_FS
    spk = np.load(C.EEG_CACHE / rec["spk"], mmap_mode="r")
    ax[1].step(t_eeg, np.where(np.array(spk) < 0, np.nan, spk), where="post",
               label="attended ear (179/184)", lw=1.5)
    if post is not None and np.isfinite(post).any():
        ax[1].plot(np.arange(len(post)) / C.CODEC_RATE, post, alpha=.8, lw=1,
                   label="model posterior p(right)")
    ax[1].set_yticks([0, 1])
    ax[1].set_yticklabels([f"left/{rec['left']} (179)", f"right/{rec['right']} (184)"])
    ax[1].legend(loc="upper right", fontsize=7)
    for t in rec["switch_times"]:
        for a in ax:
            a.axvline(t, color="c", ls=":", lw=1)

    if rows:
        t = [x[1] + C.WIN_S / 2 for x in rows]
        ax[2].plot(t, [x[2] for x in rows], ".-", ms=3, label="extracted")
        ax[2].plot(t, [x[3] for x in rows], ".-", ms=3, alpha=.6, label="mixture")
        sw = [x[1] + C.WIN_S / 2 for x in rows if x[0]]
        ax[2].plot(sw, [x[2] for x in rows if x[0]], "r.", ms=7, label="window has a switch")
        ax[2].set_ylabel("SI-SDR (dB)")
        ax[2].legend(loc="lower right", fontsize=7)
    ax[2].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{tag}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", nargs="?", default="S1")
    ap.add_argument("trials", nargs="*", type=int)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    ext = Extractor(args.ckpt)
    index = [r for r in ND.load_index() if r["subject"] == args.subject]
    if args.trials:
        index = [r for r in index if r["trial"] in args.trials]
    if not index:
        raise SystemExit(f"no cached trials for {args.subject} - run prepare_data.py")

    metrics = {}
    for rec in index:
        out, mix, ref, other, post, win = reconstruct(ext, rec, args.batch)
        tag = f"{rec['subject']}_trial{rec['trial']:03d}"
        rows, m = trial_metrics(rec, out, mix, ref, other, win)
        metrics[tag] = m
        print(f"{tag} (TrialID {rec['trial_id']}, trigger {rec['trigger']}): {m}")
        save_trial(rec, out, mix, ref, post, rows, C.OUT_DIR, tag)

    (C.OUT_DIR / f"{args.subject}_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"\nwrote wavs / figures / metrics to {C.OUT_DIR}")


if __name__ == "__main__":
    main()
