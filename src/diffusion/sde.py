"""OUVE SDE (paper Eqs. 5-10) and the predictor-corrector reverse sampler.

Forward:  dx_t = gamma (y - x_t) dt + g(t) dw,   g(t) = s_min (s_max/s_min)^t sqrt(2 log(s_max/s_min))
Marginal: x_t ~ N( e^{-gamma t} x0 + (1 - e^{-gamma t}) y ,  sigma(t)^2 I )            (Eqs. 7, 8)
Reverse:  dx_t = [gamma (y - x_t) - g(t)^2 s_theta(x_t, y, t, e_ts)] dt + g(t) dw      (Eq. 10)

All tensors here are complex spectrograms (B, 1, F, T); the noise z is complex standard normal
(torch.randn_like on a complex tensor, as in SGMSE+).
"""
import math

import torch

import config as C


class OUVESDE:
    def __init__(self, gamma=C.GAMMA, sigma_min=C.SIGMA_MIN, sigma_max=C.SIGMA_MAX):
        self.gamma, self.smin, self.smax = gamma, sigma_min, sigma_max
        self.logsig = math.log(sigma_max / sigma_min)

    @staticmethod
    def _b(t):
        return t[:, None, None, None]

    def g(self, t):
        """Diffusion coefficient g(t), Eq. 6. t: (B,)."""
        return self.smin * (self.smax / self.smin) ** t * math.sqrt(2 * self.logsig)

    def mean(self, x0, y, t):
        """Eq. 7."""
        a = torch.exp(-self.gamma * self._b(t))
        return a * x0 + (1 - a) * y

    def std(self, t):
        """sigma(t), Eq. 8."""
        g, L = self.gamma, self.logsig
        var = self.smin ** 2 * ((self.smax / self.smin) ** (2 * t) - torch.exp(-2 * g * t)) * L / (g + L)
        return var.sqrt()

    def perturb(self, x0, y, t):
        """Eq. 9: x_t = mu(x0, y, t) + sigma(t) z.  Returns (x_t, z, sigma)."""
        z = torch.randn_like(x0)
        sigma = self.std(t)
        return self.mean(x0, y, t) + self._b(sigma) * z, z, sigma

    def prior(self, y):
        """Starting point of the reverse process: x_T ~ N(y, sigma(T)^2 I)."""
        t = torch.ones(y.shape[0], device=y.device)
        return y + self._b(self.std(t)) * torch.randn_like(y)


@torch.no_grad()
def sample(score_fn, sde, y, n_steps=C.N_STEPS, snr=C.SNR, corrector_steps=C.CORRECTOR_STEPS,
           t_eps=C.T_EPS, return_traj=False):
    """Predictor-corrector sampler (Song et al. 2021), as configured in the paper (Sec. 4.4):
    reverse-diffusion Euler-Maruyama predictor + annealed Langevin corrector, N steps, snr r.

    score_fn(x, t) -> score with the same shape as x (y and e_ts are closed over by the caller).
    Returns the final mean estimate x0_hat (and the trajectory of means if return_traj).
    """
    B = y.shape[0]
    ts = torch.linspace(1.0, t_eps, n_steps, device=y.device)
    x = sde.prior(y)
    x_mean, traj = x, []
    for i in range(n_steps):
        t = ts[i].expand(B)
        dt = (ts[i + 1] - ts[i]) if i < n_steps - 1 else -ts[i]     # last step: t_eps -> 0
        # ---- corrector: annealed Langevin dynamics on the score at the current time
        sig = sde._b(sde.std(t))
        for _ in range(corrector_steps):
            grad = score_fn(x, t)
            step = 2 * (snr * sig) ** 2
            x_mean = x + step * grad
            x = x_mean + torch.sqrt(2 * step) * torch.randn_like(x)
        # ---- predictor: Euler-Maruyama step of the reverse SDE (dt < 0)
        g = sde._b(sde.g(t))
        drift = sde.gamma * (y - x) - g ** 2 * score_fn(x, t)
        x_mean = x + drift * dt
        x = x_mean + g * math.sqrt(-float(dt)) * torch.randn_like(x)
        if return_traj:
            traj.append(x_mean.detach().cpu())
    return (x_mean, traj) if return_traj else x_mean
