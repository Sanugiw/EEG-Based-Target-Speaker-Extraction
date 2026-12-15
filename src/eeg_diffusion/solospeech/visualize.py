"""Latents and diffusion internals of a trained run for one validation window.

    python -m src.eeg_diffusion.solospeech.visualize --run proposed [--index 0]

Picks a 4 s validation window that contains an attention switch (the index-th one of the fixed validation list)
and writes to results/eeg_diffusion/solospeech/figs/<run>/:
  1_latents.png           every latent of the window: mixture, attended / unattended talker, EEG e(t), ear and
                          hazard probabilities, conditioner tokens, sampled estimate
  2_forward_diffusion.png x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps for several t (heatmaps + channel traces)
  3_input_concat.png      the uDiT input [x_t ; z_mix] (2048 channels) at two t
  4_velocity.png          ground-truth v = sqrt(ab_t) eps - sqrt(1 - ab_t) x0 vs. predicted v, per t, and the
                          error over all t
Latents are shown standardised (LatentNorm: per-channel training mean / std), i.e. what the network sees.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import Data, Windows
from .eval_splits import load_run
from .frozen import ROOT, load_cfg
from .w2v import make_codec

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"
CMAP = "RdBu_r"          # diverging, centred on 0 (standardised latents)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})


def heat(ax, x, title, fs, lim=3.0, ylabel="channel (index in shown set)", switch=None):
    """x (C, T) -> heatmap with seconds on the x axis."""
    T = x.shape[1]
    im = ax.imshow(x, aspect="auto", origin="lower", cmap=CMAP, vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[0, T / fs, 0, x.shape[0]])
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    if switch is not None:
        ax.axvline(switch, color="k", ls="--", lw=1)
    return im


def pick_channels(x0, k=3):
    return np.argsort(x0.std(1))[-k:][::-1]                     # most variable target channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="proposed")
    ap.add_argument("--index", type=int, default=0, help="which switch window of the validation list")
    a = ap.parse_args()
    dev = "cuda"
    cfg = load_cfg()
    out = ROOT / cfg["paths"]["results"] / "figs" / a.run
    out.mkdir(parents=True, exist_ok=True)

    data = Data(cfg, ROOT / cfg["paths"]["cache"] / "eeg_feats.npy")
    ds = Windows(data, cfg, "val", train=False, n_fixed=96, seed=1)
    def sw_frame(it):
        lab = ds.get(*it)["lab50"].numpy()
        ch = np.flatnonzero(np.diff(lab))
        return ch[0] + 1 if len(ch) else -1
    sw_items = [it for it in ds.fixed if 50 <= sw_frame(it) <= 150]     # switch between 1 s and 3 s
    li, s0 = sw_items[a.index]
    b = {k: v[None].to(dev) for k, v in ds.get(li, s0).items()}
    l = data.listens[li]
    lab = b["lab50"][0].cpu().numpy()
    sw_t = float(np.flatnonzero(np.diff(lab))[0] + 1) / 50
    tag = f"{a.run} · {l.get('subject', '?')} {l['mix_file']} · val window {s0 / 16000:.1f}–{s0 / 16000 + 4:.1f} s"

    model, ck = load_run(a.run, dev)
    dac = make_codec(ck["cfg"], dev)
    diff, norm = model.diff, model.latnorm
    torch.manual_seed(0)
    with torch.no_grad():
        zm, zt, zo = (dac.encode(b[k].float()) for k in ("mix", "target", "other"))
        xm, x0, xo = norm.norm(zm, "mix"), norm.norm(zt, "target"), norm.norm(zo, "target")
        T = x0.shape[1]
        cond = model.cond(b["feats"], T)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zhat = model.sample(zm, b["feats"], 20, generator=torch.Generator(device=dev).manual_seed(0))
        xhat = norm.norm(zhat.float(), "target")
    np_ = lambda t: t[0].float().cpu().numpy().T                 # (1, T, C) -> (C, T)
    XM, X0, XO, XH, C = np_(xm), np_(x0), np_(xo), np_(xhat), np_(cond)
    SUB = np.sort(np.argsort(X0.std(1))[-64:])                    # 64 most variable target channels of 1024
    sub = lambda x: x[SUB]
    feats = b["feats"][0].float().cpu().numpy()[-256:]            # window part, 64 Hz
    E, ear, haz = feats[:, :64].T, 1 / (1 + np.exp(-feats[:, 64])), 1 / (1 + np.exp(-feats[:, 65]))
    att_right = (lab == 1).astype(float)

    # ---------------------------------------------------------------- 1. all latents
    fig, axs = plt.subplots(7, 1, figsize=(11, 15), sharex=True,
                            gridspec_kw=dict(height_ratios=[3, 3, 3, 1.6, 1.2, 2.2, 3]))
    heat(axs[0], sub(XM), "Mixture latent z_m (DAC 1024 × 50 Hz; 64 shown)", 50, switch=sw_t)
    heat(axs[1], sub(X0), "Target latent z_y (attended talker, switches at the dashed line)", 50, switch=sw_t)
    heat(axs[2], sub(XO), "Unattended talker latent (not a model input)", 50, switch=sw_t)
    heat(axs[3], E / (E.std() + 1e-6), "EEG latent e(t) from frozen NODE_V2 (64 × 64 Hz)", 64, switch=sw_t)
    ax = axs[4]
    tt = np.arange(256) / 64
    ax.plot(tt, ear, color=BLUE, lw=2, label="P(attend right) = σ(ear)")
    ax.plot(tt, haz, color=ORANGE, lw=2, label="P(switch) = σ(hazard)")
    ax.step(np.arange(T) / 50, att_right, where="post", color=GRAY, lw=1.2, ls=":", label="true: attending right")
    ax.axvline(sw_t, color="k", ls="--", lw=1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("probability")
    ax.set_title("NODE_V2 ear and hazard heads", loc="left")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    heat(axs[5], C / (C.std() + 1e-6), "Conditioner tokens (causal resampler 64 → 50 Hz + MLP, 256 × 50 Hz)", 50,
         switch=sw_t)
    im = heat(axs[6], sub(XH), "Sampled estimate ẑ_y (DDIM, 20 steps, EMA weights)", 50, switch=sw_t)
    axs[-1].set_xlabel("time in window (s)")
    fig.colorbar(im, ax=axs, shrink=0.3, pad=0.01, label="standardised value")
    fig.suptitle(f"All latents of one window — {tag}", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "1_latents.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 2. forward diffusion
    ts = [0, 100, 300, 500, 700, 900, 999]
    eps = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(1), device=dev)
    xts = {t: diff.add_noise(x0, eps, torch.tensor([t], device=dev)) for t in ts}
    ab = diff.alphas_cumprod.numpy()
    chans = pick_channels(X0)
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(4, len(ts), height_ratios=[2.4, 1, 1, 1], hspace=0.45)
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[0, j])
        heat(ax, sub(np_(xts[t])), f"t = {t}\nᾱ = {ab[t]:.3f}", 50, ylabel="channel" if j == 0 else "")
        if j:
            ax.set_yticklabels([])
        ax.set_xlabel("s")
        for r, c in enumerate(chans):
            ax = fig.add_subplot(gs[1 + r, j])
            ax.plot(np.arange(T) / 50, np_(xts[t])[c], color=BLUE, lw=1.2)
            ax.plot(np.arange(T) / 50, X0[c], color=GRAY, lw=0.8, ls=":")
            ax.set_ylim(-4.5, 4.5)
            if j == 0:
                ax.set_ylabel(f"ch {c}")
            else:
                ax.set_yticklabels([])
            if r == len(chans) - 1:
                ax.set_xlabel("s")
    fig.text(0.01, 0.93, "64 of 1024 channels shown (most variable in z_y).  Forward diffusion  x_t = √ᾱ_t · z_y + √(1 − ᾱ_t) · ε   (zero terminal SNR: ᾱ_999 = 0, pure "
             "noise).  Rows 2–4: the 3 most variable channels; blue = x_t, dotted = clean z_y", fontsize=9)
    fig.suptitle(f"Forward diffusion of the target latent — {tag}", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "2_forward_diffusion.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 3. concatenated uDiT input
    fig, axs = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    for ax, t in zip(axs, (300, 700)):
        cat = np.concatenate([sub(np_(xts[t])), sub(XM)], 0)
        im = heat(ax, cat, f"[x_t ; z_m] at t = {t} (ᾱ = {ab[t]:.3f})", 50, switch=sw_t,
                  ylabel="input channel" if t == 300 else "")
        ax.axhline(64, color="k", lw=1.5)
        ax.text(0.05, 32, "noisy target x_t", color="k", fontsize=9, va="center",
                bbox=dict(facecolor="white", alpha=0.8, lw=0))
        ax.text(0.05, 96, "mixture z_m", color="k", fontsize=9, va="center",
                bbox=dict(facecolor="white", alpha=0.8, lw=0))
        ax.set_xlabel("time in window (s)")
    fig.colorbar(im, ax=axs, shrink=0.6, label="standardised value")
    fig.suptitle(f"uDiT input [x_t ; z_m] (2048 × 200 → Linear → 256); the same 64 channels of each half shown — {tag}",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "3_input_concat.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- 4. velocity: truth vs prediction
    tv = [50, 300, 600, 950]
    rows = {}
    with torch.no_grad():
        for t in tv:
            tt_ = torch.tensor([t], device=dev)
            v_true = diff.velocity(x0, eps, tt_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model.net(xts.get(t, diff.add_noise(x0, eps, tt_)), xm, tt_, cond).float()
            rows[t] = (np_(v_true), np_(v_pred))
        grid = np.arange(0, 1000, 25)
        mse, cos, mse_x0 = [], [], []
        for t in grid:
            tt_ = torch.tensor([t], device=dev)
            m_, c_, x_ = [], [], []
            for s in range(8):
                e = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(100 + s), device=dev)
                xt = diff.add_noise(x0, e, tt_)
                vt = diff.velocity(x0, e, tt_)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vp = model.net(xt, xm, tt_, cond).float()
                m_.append(((vp - vt) ** 2).mean().item())
                c_.append(torch.nn.functional.cosine_similarity(vp.flatten(), vt.flatten(), 0).item())
                x_.append(((diff.pred_x0(xt, vp, tt_) - x0) ** 2).mean().item())
            mse.append(np.mean(m_)), cos.append(np.mean(c_)), mse_x0.append(np.mean(x_))

    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(4, 4, height_ratios=[2, 2, 1.2, 1.6], hspace=0.5, wspace=0.15)
    c = chans[0]
    for j, t in enumerate(tv):
        vt, vp = rows[t]
        heat(fig.add_subplot(gs[0, j]), sub(vt), f"t = {t}: ground-truth v", 50, ylabel="channel" if j == 0 else "",
             switch=sw_t)
        heat(fig.add_subplot(gs[1, j]), sub(vp), f"t = {t}: predicted v̂", 50, ylabel="channel" if j == 0 else "",
             switch=sw_t)
        ax = fig.add_subplot(gs[2, j])
        ax.plot(np.arange(T) / 50, vt[c], color=GRAY, lw=1.6, label="v (truth)")
        ax.plot(np.arange(T) / 50, vp[c], color=ORANGE, lw=1.2, label="v̂ (predicted)")
        ax.set_title(f"channel {c}, MSE {((vp - vt) ** 2).mean():.2f}", loc="left", fontsize=9)
        ax.set_xlabel("s")
        if j == 0:
            ax.legend(fontsize=8, frameon=False)
    ax = fig.add_subplot(gs[3, :2])
    ax.plot(grid, mse, color=ORANGE, lw=2, label="velocity MSE  E‖v̂ − v‖²")
    ax.plot(grid, mse_x0, color=BLUE, lw=2, label="implied clean-latent MSE  E‖ẑ_y − z_y‖²")
    ax.axhline(1.0, color=GRAY, lw=1, ls=":")
    ax.text(990, 1.02, "variance of v", ha="right", va="bottom", fontsize=8, color=GRAY)
    ax.set_xlabel("diffusion timestep t")
    ax.set_ylabel("MSE (standardised units)")
    ax.set_title("Error vs. timestep (8 noise draws each)", loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax = fig.add_subplot(gs[3, 2:])
    ax.plot(grid, cos, color=AQUA, lw=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("diffusion timestep t")
    ax.set_ylabel("cosine(v̂, v)")
    ax.set_title("Direction agreement vs. timestep", loc="left")
    fig.text(0.01, 0.955, "Heatmaps: 64 of 1024 channels; curves over t use all channels", fontsize=9)
    fig.suptitle(f"Velocity: v = √ᾱ_t·ε − √(1−ᾱ_t)·z_y vs. uDiT prediction — {tag}", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "4_velocity.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", sorted(p.name for p in out.glob("*.png")), "->", out)


if __name__ == "__main__":
    main()
