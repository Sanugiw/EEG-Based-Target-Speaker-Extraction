"""Drifting-model internals for one validation window (same switch window as visualize.py).

    python -m src.eeg_diffusion.solospeech.visualize_drift [--run drift_proposed] [--index 0]

Writes results/eeg_diffusion/solospeech/figs/<run>/:
  d1_latents.png    mixture, attended target, unattended, one-step drift output, DDIM-20 output of `proposed`, error
  d2_field.png      drifting-field kernels w+ / w- (tau 0.1, 0.5, 1) and per-frame |attraction|, |repulsion|, |V|,
                    at initialisation (= proposed weights) and after drift training
  d3_noise.png      8 noise draws eps: per-frame spread of the outputs and their SI-SDR
  d4_pca.png        2-D PCA of the frames: target (positives), unattended, mixture, drift output, DDIM output
  d5_waveforms.png  waveforms with SI-SDR
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import Data, Windows
from .drift import TAUS, DriftExtractor
from .eval_splits import load_run
from .frozen import ROOT, load_cfg
from .metrics import si_sdr_torch
from .visualize import AQUA, BLUE, GRAY, ORANGE, heat
from .w2v import make_codec

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold"})


def field_parts(x, pos):
    scale = x.shape[-1] ** 0.5
    d_pos, d_neg = torch.cdist(x, pos) / scale, torch.cdist(x, x) / scale
    out = {}
    for tau in TAUS:
        wp, wn = torch.softmax(-d_pos / tau, -1), torch.softmax(-d_neg / tau, -1)
        out[tau] = dict(wp=wp, wn=wn, att=wp @ pos, rep=wn @ x)
    att = sum(o["att"] for o in out.values()) - len(TAUS) * x
    rep = sum(o["rep"] for o in out.values()) - len(TAUS) * x
    return out, att, rep, att - rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="drift_proposed")
    ap.add_argument("--index", type=int, default=0)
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
    li, s0 = [it for it in ds.fixed if 50 <= sw_frame(it) <= 150][a.index]
    b = {k: v[None].to(dev) for k, v in ds.get(li, s0).items()}
    l = data.listens[li]
    lab = b["lab50"][0].cpu().numpy()
    sw_t = float(np.flatnonzero(np.diff(lab))[0] + 1) / 50
    tag = f"{l['subject']} {l['mix_file'].replace('.wav', '')} · val window {s0 / 16000:.1f}–{s0 / 16000 + 4:.1f} s"

    drift, ck = load_run(a.run, dev)
    ddim, ck0 = load_run("proposed", dev)
    init = DriftExtractor(ck0["cfg"], ck0["stats"])
    init.load_state_dict(ck0["ema"])
    init = init.to(dev).eval()
    dac = make_codec(ck["cfg"], dev)
    norm = drift.latnorm
    win = data.win
    with torch.no_grad():
        zm, zt, zo = (dac.encode(b[k].float()) for k in ("mix", "target", "other"))
        xm, x0, xo = norm.norm(zm, "mix"), norm.norm(zt, "target"), norm.norm(zo, "target")
        T = x0.shape[1]
        eps = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(0), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xd = drift.generate(xm, drift.cond(b["feats"], T), eps).float()
            xi = init.generate(xm, init.cond(b["feats"], T), eps).float()
            zdd = ddim.sample(zm, b["feats"], 20, generator=torch.Generator(device=dev).manual_seed(0))
        xdd = norm.norm(zdd.float(), "target")
        wav = {k: b[k][0].float() for k in ("mix", "target", "other")}
        wav["drift (1 step)"] = dac.decode(norm.denorm(xd, "target"), win)[0]
        wav["DDIM-20 (proposed)"] = dac.decode(zdd.float(), win)[0]
        wav["drift at init (1 step)"] = dac.decode(norm.denorm(xi, "target"), win)[0]
    np_ = lambda t: t[0].float().cpu().numpy().T
    XM, X0, XO, XD, XDD = map(np_, (xm, x0, xo, xd, xdd))
    SUB = np.sort(np.argsort(X0.std(1))[-64:])
    feats = b["feats"][0].float().cpu().numpy()[-256:]
    ear, haz = 1 / (1 + np.exp(-feats[:, 64])), 1 / (1 + np.exp(-feats[:, 65]))
    sis = {k: si_sdr_torch(v, wav["target"]).item() for k, v in wav.items()}

    # ------------------------------------------------ d1 latents
    fig, axs = plt.subplots(7, 1, figsize=(11, 15), sharex=True,
                            gridspec_kw=dict(height_ratios=[3, 3, 3, 1.3, 3, 3, 3]))
    heat(axs[0], XM[SUB], "Mixture latent z_m (input; 64 of 1024 channels)", 50, switch=sw_t)
    heat(axs[1], X0[SUB], "Attended target z_y (positives of the drifting field)", 50, switch=sw_t)
    heat(axs[2], XO[SUB], "Unattended talker (not an input)", 50, switch=sw_t)
    tt = np.arange(256) / 64
    axs[3].plot(tt, ear, color=BLUE, lw=2, label="P(attend right)")
    axs[3].plot(tt, haz, color=ORANGE, lw=2, label="P(switch)")
    axs[3].step(np.arange(T) / 50, (lab == 1).astype(float), where="post", color=GRAY, ls=":", label="true: right")
    axs[3].set_ylim(-0.05, 1.05)
    axs[3].set_title("NODE_V2 ear and hazard (EEG cue)", loc="left")
    axs[3].legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    axs[3].axvline(sw_t, color="k", ls="--", lw=1)
    heat(axs[4], XD[SUB], f"Drift output x̂ = −uDiT(ε, z_m, t=999, C), 1 step — SI-SDR {sis['drift (1 step)']:.1f} dB",
         50, switch=sw_t)
    heat(axs[5], XDD[SUB], f"DDIM-20 output of proposed — SI-SDR {sis['DDIM-20 (proposed)']:.1f} dB", 50, switch=sw_t)
    im = heat(axs[6], (XD - X0)[SUB], "Drift error x̂ − z_y", 50, switch=sw_t)
    axs[-1].set_xlabel("time in window (s)")
    fig.colorbar(im, ax=axs, shrink=0.3, pad=0.01, label="standardised value")
    fig.suptitle(f"Drift model, one validation window — {tag}", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "d1_latents.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------ d2 field
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.1])
    for row, (name, x) in enumerate((("at initialisation (proposed weights)", xi), ("after drift training", xd))):
        parts, att, rep, V = field_parts(x[0:1], x0[0:1])
        for c, tau in enumerate(TAUS):
            ax = fig.add_subplot(gs[row, c])
            w = parts[tau]["wp"][0].cpu().numpy()
            ax.imshow(w, aspect="auto", origin="lower", cmap="magma", extent=[0, T / 50, 0, T / 50],
                      vmin=0, vmax=np.percentile(w, 99.5))
            ax.set_title(f"w⁺ (to target frames), τ = {tau}", loc="left")
            ax.set_xlabel("target frame time (s)")
            ax.set_ylabel(f"{'init' if row == 0 else 'trained'}: generated frame (s)")
        ax = fig.add_subplot(gs[row, 3])
        t50 = np.arange(T) / 50
        for v, col, lab_ in ((att, AQUA, "|attraction|"), (rep, ORANGE, "|repulsion|"), (V, BLUE, "|V|")):
            ax.plot(t50, v[0].norm(dim=-1).cpu().numpy() / 32, color=col, lw=1.5, label=lab_)
        ax.axvline(sw_t, color="k", ls="--", lw=1)
        ax.set_title(f"per-frame field norms ({name})", loc="left", fontsize=9)
        ax.set_xlabel("time (s)")
        ax.legend(fontsize=7, frameon=False)
    ax = fig.add_subplot(gs[2, :2])
    for name, x, col in (("init", xi, GRAY), ("trained", xd, BLUE)):
        d = (torch.cdist(x, x0)[0] / 32).diagonal().cpu().numpy()
        ax.plot(np.arange(T) / 50, d, color=col, lw=1.5, label=f"{name}: mean {d.mean():.2f}")
    d = (torch.cdist(xo, x0)[0] / 32).diagonal().cpu().numpy()
    ax.plot(np.arange(T) / 50, d, color=ORANGE, lw=1, ls=":", label=f"unattended talker: mean {d.mean():.2f}")
    ax.axvline(sw_t, color="k", ls="--", lw=1)
    ax.set_title("frame distance to the attended target, ‖x̂_n − y_n‖ / √1024", loc="left")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8, frameon=False)
    ax = fig.add_subplot(gs[2, 2:])
    for name, x, col in (("init", xi, GRAY), ("trained", xd, BLUE)):
        wn = field_parts(x[0:1], x0[0:1])[0][0.1]["wn"][0]
        ax.plot(np.arange(T) / 50, wn.diagonal().cpu().numpy(), color=col, lw=1.5, label=name)
    ax.set_title("self-weight w⁻_nn at τ = 0.1 (1 = frame repels only itself)", loc="left")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Drifting field V(x̂) = Σ_τ [w⁺·y⁺ − w⁻·x̂] on this window", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "d2_field.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------ d3 noise draws
    outs, s_list = [], []
    with torch.no_grad():
        cond = drift.cond(b["feats"], T)
        for s in range(8):
            e = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(100 + s), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = drift.generate(xm, cond, e).float()
            outs.append(x)
            s_list.append(si_sdr_torch(dac.decode(norm.denorm(x, "target"), win)[0], wav["target"]).item())
    O = torch.cat(outs)
    spread = O.std(0).mean(-1).cpu().numpy()
    tgt_dev = (O.mean(0) - x0[0]).abs().mean(-1).cpu().numpy()
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    axs[0].plot(np.arange(T) / 50, spread, color=BLUE, lw=1.5, label="std over 8 noise draws")
    axs[0].plot(np.arange(T) / 50, tgt_dev, color=ORANGE, lw=1.5, label="|mean output − target|")
    axs[0].axvline(sw_t, color="k", ls="--", lw=1)
    axs[0].set(title="How much the noise ε changes the one-step output (channel mean)", xlabel="time (s)")
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].bar(range(8), s_list, color=BLUE)
    axs[1].axhline(np.mean(s_list), color="k", ls=":", lw=1)
    axs[1].set(title=f"SI-SDR per draw (mean {np.mean(s_list):.2f}, sd {np.std(s_list):.2f} dB)", xlabel="seed",
               ylabel="dB")
    fig.tight_layout()
    fig.savefig(out / "d3_noise.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------ d4 PCA
    sets = [("attended target (positives)", X0, ORANGE, "o"), ("unattended talker", XO, GRAY, "x"),
            ("mixture", XM, "#a6a6a6", "."), ("drift output", XD, BLUE, "^"), ("DDIM-20 output", XDD, AQUA, "s")]
    allf = np.concatenate([s[1].T for s in sets])
    mu = allf.mean(0)
    _, _, Vt = np.linalg.svd(X0.T - X0.T.mean(0), full_matrices=False)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, x, col, m in sets:
        p = (x.T - mu) @ Vt[:2].T
        ax.scatter(p[:, 0], p[:, 1], s=10, color=col, marker=m, alpha=0.7, label=name)
    ax.set(title="Frames of this window projected on the target's first 2 principal axes", xlabel="PC 1",
           ylabel="PC 2")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "d4_pca.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------ d5 waveforms
    keys = ["mix", "target", "other", "drift (1 step)", "DDIM-20 (proposed)", "drift at init (1 step)"]
    names = {"mix": "mixture", "target": "attended talker", "other": "unattended talker"}
    fig, axs = plt.subplots(len(keys), 1, figsize=(11, 10), sharex=True, sharey=True)
    tw = np.arange(win) / 16000
    for ax, k in zip(axs, keys):
        ax.plot(tw, wav[k].cpu().numpy(), lw=0.3, color=BLUE if "drift" in k else GRAY if k == "mix" else ORANGE
                if k == "target" else AQUA if "DDIM" in k else "#999")
        ax.axvline(sw_t, color="k", ls="--", lw=1)
        extra = "" if k == "target" else f" — SI-SDR to attended {sis[k]:.1f} dB"
        ax.set_title(names.get(k, k) + extra, loc="left")
    axs[-1].set_xlabel("time (s); dashed = attention switch")
    fig.tight_layout()
    fig.savefig(out / "d5_waveforms.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print({k: round(v, 2) for k, v in sis.items()}, "noise draws", np.round(s_list, 2), "->", out)


if __name__ == "__main__":
    main()
