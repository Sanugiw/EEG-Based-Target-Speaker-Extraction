"""Variance-preserving diffusion with a zero-terminal-SNR squaredcos_cap_v2 schedule, v-prediction and DDIM.

Re-implements diffusers' DDPMScheduler / DDIMScheduler for this configuration (diffusers is not installed):
  betas_for_alpha_bar (cosine, max_beta 0.999) -> rescale_zero_terminal_snr (Lin et al. 2024, Alg. 1)
  x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps,   v = sqrt(ab_t) eps - sqrt(1 - ab_t) x0
  DDIM (eta = 0), trailing spacing, final alpha = 1, no clipping.
"""
import math

import numpy as np
import torch


def cosine_betas(T, max_beta=0.999):
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return np.array([min(1 - f((i + 1) / T) / f(i / T), max_beta) for i in range(T)], dtype=np.float64)


def rescale_zero_terminal_snr(betas):
    sqrt_ab = np.sqrt(np.cumprod(1.0 - betas))
    s0, sT = sqrt_ab[0], sqrt_ab[-1]
    sqrt_ab = (sqrt_ab - sT) * s0 / (s0 - sT)
    ab = sqrt_ab ** 2
    alphas = np.concatenate([ab[:1], ab[1:] / ab[:-1]])
    return 1.0 - alphas


class VDiffusion:
    def __init__(self, num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", rescale_betas_zero_snr=True,
                 timestep_spacing="trailing", **_):
        assert beta_schedule == "squaredcos_cap_v2" and timestep_spacing == "trailing"
        self.T = num_train_timesteps
        betas = cosine_betas(self.T)
        if rescale_betas_zero_snr:
            betas = rescale_zero_terminal_snr(betas)
        self.alphas_cumprod = torch.tensor(np.cumprod(1.0 - betas), dtype=torch.float32)

    def _ab(self, t, like):
        return self.alphas_cumprod.to(like.device)[t].view(-1, *[1] * (like.dim() - 1))

    def add_noise(self, x0, eps, t):
        ab = self._ab(t, x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    def velocity(self, x0, eps, t):
        ab = self._ab(t, x0)
        return ab.sqrt() * eps - (1 - ab).sqrt() * x0

    def pred_x0(self, x_t, v, t):
        ab = self._ab(t, x_t)
        return ab.sqrt() * x_t - (1 - ab).sqrt() * v

    def pred_eps(self, x_t, v, t):
        ab = self._ab(t, x_t)
        return (1 - ab).sqrt() * x_t + ab.sqrt() * v

    def timesteps(self, n):
        return (np.round(np.arange(self.T, 0, -self.T / n)) - 1).astype(np.int64)

    def ddim_step(self, x_t, v, t, t_prev):
        x0, eps = self.pred_x0(x_t, v, t), self.pred_eps(x_t, v, t)
        ab_prev = self._ab(t_prev, x_t) if t_prev[0] >= 0 else torch.ones_like(x_t[:, :1, :1])
        return ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps, x0

    @torch.no_grad()
    def sample(self, v_fn, shape, steps, generator=None, device="cuda", trajectory=False):
        x = torch.randn(shape, generator=generator, device=device)
        ts = self.timesteps(steps)
        traj = []
        for i, t in enumerate(ts):
            tt = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            tp = torch.full_like(tt, int(ts[i + 1]) if i + 1 < len(ts) else -1)
            x, x0 = self.ddim_step(x, v_fn(x, tt), tt, tp)
            if trajectory:
                traj.append(x0.detach())
        return (x, traj) if trajectory else x
