"""Plot the two latents that will condition the diffusion model, for one listen (subject x trial):
  EEG     NODE_V2 encoder (frozen checkpoint) -> e(t), 64-d at 64 Hz (+ hazard h(t), ear logit if side-aware)
  speech  mixture = left talker + right talker -> frozen DAC 16 kHz encoder -> 1024-d at 50 Hz (before quantisation)

    cd src/eeg_diffusion; PY=../../.venv/bin/python
    $PY plot_latents.py                                  # S1, its first test trial, side-aware conv+fs seed 0
    $PY plot_latents.py --subject S3 --trial_id 15 --run attn_s0_fs --save

Output: results/eeg_diffusion/figs/latents_<subject>_trial<id>_<run>.png (+ cache/eeg_diffusion/*.npz with --save).
Runs on CPU by default (the GPU is shared); one listen takes ~20 s.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "NODE_V2"))
import config as NC                                     # NODE_V2's config (this folder has none)
from data import Store, audio_path, load_stereo
from model import System

from resample import audio_offset

DAC_FS = 50                                             # 16 kHz DAC: hop 320
OUT_FIG = ROOT / "results" / "eeg_diffusion" / "figs"
OUT_CACHE = ROOT / "cache" / "eeg_diffusion"


def load_node(run, stage):
    path = NC.CKPT_DIR / run / f"stage{stage}_best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck, path


@torch.no_grad()
def eeg_latent(store, listen, ck):
    side = ck.get("side", "blind")
    system = System(len(store.subjects), store.n_feat, ck["time"], ck["switch"], bool(ck.get("probe_eeg", 1)), side)
    system.load_state_dict(ck["model"])
    system.eval()
    b = store.full_batch([listen])
    out = system.enc(torch.from_numpy(b["eeg"]), torch.from_numpy(b["subj"]))
    return dict(e=out["e_full"][0].T.numpy(),                       # (64, 3840), incl. the 2 s warm-up
                haz=torch.sigmoid(out["haz_full"][0]).numpy(),
                ear=None if out["ear"] is None else torch.sigmoid(out["ear"][0]).numpy(),   # from the warm-up on
                side=side)


@torch.no_grad()
def speech_latent(mix, device):
    import dac
    model = dac.DAC.load(dac.utils.download(model_type="16khz")).to(device).eval()
    x = torch.from_numpy(mix)[None, None].to(device)
    z = model.encoder(model.preprocess(x, NC.SR))                    # (1, 1024, T50) continuous latent
    return z[0].cpu().numpy()


def zscore(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)


def shade_attention(ax, lab128, ymax=None):
    """Background: blue = attending left, red = attending right, white = before the first marker."""
    t = np.arange(len(lab128)) / NC.EEG_FS
    for side, color in ((0, "tab:blue"), (1, "tab:red")):
        ax.fill_between(t, 0, 1, where=lab128 == side, color=color, alpha=0.12, step="post",
                        transform=ax.get_xaxis_transform(), linewidth=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S1")
    ap.add_argument("--trial_id", type=int, default=None, help="StimList TrialID; default: the subject's first test trial")
    ap.add_argument("--run", default="convside_s0_fs")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", action="store_true", help="also save the latents (float16) to cache/eeg_diffusion/")
    args = ap.parse_args()

    store = Store(need_audio=False)
    cands = [l for l in store.listens if l["subject"] == args.subject and
             (l["trial_id"] == args.trial_id if args.trial_id is not None else l["split"] == "test")]
    if not cands:
        raise SystemExit(f"no listen for {args.subject} trial_id {args.trial_id}")
    listen = cands[0]
    ck, path = load_node(args.run, args.stage)
    print(f"{args.subject} trial_id {listen['trial_id']} ({listen['mix_file']}, {listen['split']}), {path.name} of {args.run}")

    stereo = load_stereo(audio_path(listen["mix_file"]))[:, :NC.TRIAL_SAMPLES * NC.SR // NC.EEG_FS]
    mix = stereo[0] + stereo[1]                                      # mono mixture = left + right
    eeg = eeg_latent(store, listen, ck)
    z = speech_latent(mix, args.device)
    lab = listen["labels"]
    print(f"e(t) {eeg['e'].shape} at 64 Hz, DAC {z.shape} at {DAC_FS} Hz")

    # ------------------------------------------------------------------ figure
    t_wav = np.arange(len(mix)) / NC.SR
    t_e = (np.arange(eeg["e"].shape[1]) + 1) / NC.MODEL_FS
    t_z = (np.arange(z.shape[1]) + 1) / DAC_FS
    warm = NC.WARMUP_S
    lab64 = lab[1::2]                                                # label at the end of each 64 Hz frame
    keep_e = (t_e > warm) & (lab64 >= 0)
    lab50 = lab[np.minimum((np.arange(z.shape[1]) + 1) * NC.EEG_FS // DAC_FS - 1, len(lab) - 1)]
    keep_z = (t_z > warm) & (lab50 >= 0)

    fig = plt.figure(figsize=(16, 17))
    gs = fig.add_gridspec(6, 2, height_ratios=[1, 1.4, 1.4, 1, 1, 1.6], hspace=0.45, wspace=0.18)
    ax_w = fig.add_subplot(gs[0, :])
    for row, name, c in ((stereo[0], "left talker", "tab:blue"), (stereo[1], "right talker", "tab:red")):
        ax_w.plot(t_wav[::40], row[::40], lw=0.4, color=c, alpha=0.7, label=name)
    ax_w.plot(t_wav[::40], mix[::40] + 1.2 * np.abs(mix).max(), lw=0.4, color="k", label="mixture (offset)")
    shade_attention(ax_w, lab)
    ax_w.set_title(f"{args.subject}, trial {listen['trial_id']} ({listen['mix_file']}, left talker {listen['left_gender']}); "
                   "shading = attended ear (blue left, red right)")
    ax_w.legend(loc="upper right", fontsize=8, ncol=3)

    ax_z = fig.add_subplot(gs[1, :], sharex=ax_w)
    ax_z.imshow(np.clip(zscore(z), -3, 3), aspect="auto", origin="lower", cmap="RdBu_r",
                extent=[0, t_z[-1], 0, z.shape[0]], interpolation="nearest")
    ax_z.set_ylabel("DAC channel")
    ax_z.set_title(f"speech latent: DAC encoder of the mixture, {z.shape[0]} x {DAC_FS} Hz (z-scored per channel)")

    ax_e = fig.add_subplot(gs[2, :], sharex=ax_w)
    ax_e.imshow(np.clip(zscore(eeg["e"]), -3, 3), aspect="auto", origin="lower", cmap="RdBu_r",
                extent=[0, t_e[-1], 0, eeg["e"].shape[0]], interpolation="nearest")
    ax_e.axvline(warm, color="k", ls="--", lw=1)
    ax_e.set_ylabel("e(t) dim")
    ax_e.set_title(f"EEG latent: NODE_V2 e(t), {eeg['e'].shape[0]} x {NC.MODEL_FS} Hz (z-scored per dim; "
                   f"dashed = end of the {warm:.0f} s warm-up)")

    def pca_traces(ax, a, t, keep, title):
        p = PCA(3).fit(a[:, keep].T)
        pcs = p.transform(a.T)
        for k in range(3):
            ax.plot(t, pcs[:, k], lw=0.6, label=f"PC{k + 1} ({100 * p.explained_variance_ratio_[k]:.0f} %)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        return pcs

    ax_pz = fig.add_subplot(gs[3, :], sharex=ax_w)
    shade_attention(ax_pz, lab)
    pcs_z = pca_traces(ax_pz, z, t_z, keep_z, "speech latent, first 3 principal components")
    ax_pe = fig.add_subplot(gs[4, :], sharex=ax_w)
    shade_attention(ax_pe, lab)
    pcs_e = pca_traces(ax_pe, eeg["e"], t_e, keep_e, "EEG latent, first 3 principal components; "
                       "black = switch hazard h(t)" + (", grey = P(attend right) from the ear head" if eeg["ear"] is not None else ""))
    ax_h = ax_pe.twinx()
    ax_h.plot(t_e, eeg["haz"], color="k", lw=0.8)
    if eeg["ear"] is not None:
        ax_h.plot(t_e[int(warm * NC.MODEL_FS):], eeg["ear"], color="0.5", lw=0.8)
    ax_h.set_ylim(0, 1)
    ax_h.set_ylabel("probability")
    ax_pe.set_xlabel("time (s)")

    for col, pcs, keep, lab_k, name in ((0, pcs_z, keep_z, lab50, "speech latent (DAC)"),
                                        (1, pcs_e, keep_e, lab64, "EEG latent e(t)")):
        ax = fig.add_subplot(gs[5, col])
        for side, color, nm in ((0, "tab:blue", "attend left"), (1, "tab:red", "attend right")):
            m = keep & (lab_k == side)
            ax.scatter(pcs[m, 0], pcs[m, 1], s=2, alpha=0.3, color=color, label=f"{nm} ({m.sum()} frames)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{name}: frames coloured by attended ear")
        ax.legend(fontsize=8, markerscale=4)

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    out = OUT_FIG / f"latents_{args.subject}_trial{listen['trial_id']}_{args.run}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)

    if args.save:
        OUT_CACHE.mkdir(parents=True, exist_ok=True)
        npz = OUT_CACHE / f"latents_{args.subject}_trial{listen['trial_id']}_{args.run}.npz"
        np.savez(npz, e=eeg["e"].astype(np.float16), haz=eeg["haz"].astype(np.float16),
                 z_mix=z.astype(np.float16), labels=lab, warmup_dac_frame=audio_offset(warm))
        print("wrote", npz)


if __name__ == "__main__":
    main()
