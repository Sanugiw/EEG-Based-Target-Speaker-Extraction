"""Paper Fig. 1 on our data: the forward OUVE process from the target talker x0 to the mixture y,
and (with a trained checkpoint) the reverse process conditioned on the target embedding.

    python visualize_sde.py                    # forward process + sigma(t) / mean schedule
    python visualize_sde.py --reverse          # also the reverse trajectory for both targets

-> results/diffusion/figs/sde_forward.png, sde_schedule.png, sde_reverse.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
import spec
from dataset import Store
from plots import GRAY, INK2, LEFT, RIGHT, THIRD, _save
from sde import OUVESDE


def show(ax, s, title, vmin=-3.5, vmax=0):
    ax.imshow(np.log10(s.abs().squeeze().numpy() + 1e-4), origin="lower", aspect="auto", cmap="magma",
              vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial", type=int, default=C.TEST_TRIALS[0])
    p.add_argument("--start_s", type=float, default=10.0)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()

    store, sde = Store(), OUVESDE()
    s = store.by_trial()[a.trial]
    i0 = int(a.start_s * C.SR)
    left = torch.from_numpy(store.src[s, 0, i0:i0 + C.WIN])[None]
    right = torch.from_numpy(store.src[s, 1, i0:i0 + C.WIN])[None]
    x0, y, norm, n = spec.to_specs(left, left + right)

    # forward process x_t ~ N(mu(x0, y, t), sigma(t)^2), Eq. 9
    torch.manual_seed(0)
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, ax = plt.subplots(1, len(ts) + 1, figsize=(16, 3))
    for k, t in enumerate(ts):
        tt = torch.tensor([t])
        xt = x0 if t == 0 else sde.perturb(x0, y, tt)[0]
        show(ax[k], xt, f"x_t, t={t:g}" + ("  (target: left talker)" if t == 0 else ""))
    show(ax[-1], y, "y: mixture (mean at t -> inf)")
    fig.suptitle("Forward OUVE SDE: dx = gamma (y - x) dt + g(t) dw   (log |compressed STFT|)", x=0.01, ha="left")
    _save(fig, C.OUT_DIR / "figs" / "sde_forward.png")

    t = torch.linspace(0, 1, 200)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(t, sde.std(t), color=LEFT, label="sigma(t)  (Eq. 8)")
    ax[0].plot(t, sde.g(t), color=RIGHT, label="g(t)  (Eq. 6)")
    ax[0].axvline(C.T_EPS, color=GRAY, lw=1, ls="--")
    ax[0].set(xlabel="t", title="Noise schedule")
    ax[0].legend()
    ax[1].plot(t, torch.exp(-C.GAMMA * t), color=LEFT, label="weight of x0")
    ax[1].plot(t, 1 - torch.exp(-C.GAMMA * t), color=THIRD, label="weight of y")
    ax[1].set(xlabel="t", title=f"Mean mu(x0, y, t) interpolation (gamma={C.GAMMA})")
    ax[1].legend()
    ax[1].text(0.55, 0.45, f"at t=1 the mean is still\n{np.exp(-C.GAMMA):.2f} x0 + {1 - np.exp(-C.GAMMA):.2f} y\n"
               "(the prior mismatch of OUVE)", color=INK2, fontsize=8)
    _save(fig, C.OUT_DIR / "figs" / "sde_schedule.png")

    if a.reverse:
        from extract import extract, load_model
        model, _ = load_model()
        mix = left + right
        embs = torch.from_numpy(np.stack([store.enrollment(s, k, i0, C.WIN, "chunk", np.random.default_rng(0))
                                          for k in (0, 1)]))
        torch.manual_seed(0)
        est, traj = extract(model, mix.repeat(2, 1), embs, return_traj=True)
        traj = traj[0]
        steps = [0, len(traj) // 4, len(traj) // 2, 3 * len(traj) // 4, len(traj) - 1]
        fig, ax = plt.subplots(2, len(steps) + 1, figsize=(16, 5.5))
        for r, (name, ref) in enumerate((("LEFT", left), ("RIGHT", right))):
            for c, k in enumerate(steps):
                show(ax[r, c], traj[k][r:r + 1], f"e_ts={name}: step {k + 1}/{len(traj)}")
            show(ax[r, -1], spec.stft(spec.pad(ref / norm)), f"ground truth {name}")
        fig.suptitle("Reverse SDE from the same mixture, conditioned on each talker's ECAPA embedding",
                     x=0.01, ha="left")
        _save(fig, C.OUT_DIR / "figs" / "sde_reverse.png")


if __name__ == "__main__":
    main()
