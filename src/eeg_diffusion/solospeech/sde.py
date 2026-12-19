"""DiffSpEx score-based diffusion (Nguyen et al. 2023, OUVE SDE) in place of DDIM, in the DAC latent space.

Only the diffusion part of the SoloSpeech extractor changes; DAC (encoder + decoder), NODE_V2, the conditioner and
the uDiT stay as in `proposed`, and training starts from its trained weights (best_sisdr.pt, EMA).

Latents: x0 = target, y = mixture, both standardised with the TARGET statistics so the process lives in one space
(the uDiT still receives the mixture standardised with the mixture statistics, exactly as in `proposed`).
Forward SDE (DiffSpEx eq. 5-9):  dx = gamma (y - x) dt + g(t) dw
    mean  mu(x0, y, t) = e^{-gamma t} x0 + (1 - e^{-gamma t}) y
    var   sigma(t)^2 = s_min^2 ((s_max/s_min)^{2t} - e^{-2 gamma t}) log(s_max/s_min) / (gamma + log(s_max/s_min))
    g(t) = s_min (s_max/s_min)^t sqrt(2 log(s_max/s_min))
Score network: the uDiT predicts the clean latent x0_hat (its 256-d bottleneck cannot carry 1024-d i.i.d. noise:
noise prediction plateaued at MSE 0.87 in the first run, sde_proposed_eps). The score follows from it (Tweedie):
    z_hat = (x_t - mu(x0_hat, y, t)) / sigma(t),   s = -z_hat / sigma(t)
Its time input is 999 t, the scale it was trained on in `proposed`.
Loss: || x0_hat - x0 ||^2 = sigma^2 e^{2 gamma t} || z_hat - z ||^2 (eq. 11 with a different weighting over t)
Sampler: predictor-corrector (reverse Euler-Maruyama + one annealed Langevin step, r = 0.5), from x_T = y + sigma(1) z.
"""
import math

import torch

from .model import Extractor


class OUVE:
    def __init__(self, gamma=2.0, sigma_min=0.05, sigma_max=1.0, t_eps=0.03, snr=0.5, **_):
        self.gamma, self.smin, self.smax, self.t_eps, self.r = gamma, sigma_min, sigma_max, t_eps, snr
        self.logk = math.log(sigma_max / sigma_min)

    def mean(self, x0, y, t):
        e = torch.exp(-self.gamma * t).view(-1, 1, 1)
        return e * x0 + (1 - e) * y

    def sigma(self, t):
        v = self.smin ** 2 * ((self.smax / self.smin) ** (2 * t) - torch.exp(-2 * self.gamma * t)) * self.logk \
            / (self.gamma + self.logk)
        return v.clamp_min(1e-10).sqrt()

    def g(self, t):
        return self.smin * (self.smax / self.smin) ** t * math.sqrt(2 * self.logk)


class SDEExtractor(Extractor):
    def __init__(self, cfg, stats):
        super().__init__(cfg, stats)
        self.sde = OUVE(**cfg.get("sde", {}))
        r = cfg.get("regularization", {})
        self.cond_dropout, self.cond_noise = r.get("cond_dropout", 0.0), r.get("cond_noise", 0.0)

    def x0hat(self, x, xm, t, cond):
        return -self.net(x, xm, t * 999.0, cond).float()      # minus: at high noise x0 = -v (init from proposed)

    def zhat(self, x, xm, t, cond, y):
        return (x - self.sde.mean(self.x0hat(x, xm, t, cond), y, t)) / self.sde.sigma(t).view(-1, 1, 1)

    def reg_feats(self, feats):
        """Training only: Gaussian noise on the EEG features, then whole-example condition dropout."""
        if not self.training:
            return feats
        if self.cond_noise > 0:
            feats = feats + self.cond_noise * feats.std(dim=(1, 2), keepdim=True) * torch.randn_like(feats)
        if self.cond_dropout > 0:
            keep = (torch.rand(feats.shape[0], 1, 1, device=feats.device) >= self.cond_dropout).to(feats.dtype)
            feats = feats * keep
        return feats

    def loss(self, z_mix, z_tgt, feats, cue=None):
        x0 = self.latnorm.norm(z_tgt, "target").float()
        y = self.latnorm.norm(z_mix, "target").float()
        xm = self.latnorm.norm(z_mix, "mix")
        B, T, _ = x0.shape
        t = torch.rand(B, device=x0.device) * (1 - self.sde.t_eps) + self.sde.t_eps
        z = torch.randn_like(x0)
        xt = self.sde.mean(x0, y, t) + self.sde.sigma(t).view(-1, 1, 1) * z
        return ((self.x0hat(xt, xm, t, self.cond(self.reg_feats(feats), T, cue)) - x0) ** 2).mean()

    @torch.no_grad()
    def sample(self, z_mix, feats, steps=30, cue=None, generator=None, trajectory=False, corrector=True):
        y = self.latnorm.norm(z_mix, "target").float()
        xm = self.latnorm.norm(z_mix, "mix")
        cond = self.cond(feats, y.shape[1], cue)
        B, dev, sde = y.shape[0], y.device, self.sde
        rn = lambda: torch.randn(y.shape, generator=generator, device=dev)
        x = y + sde.sigma(torch.ones(B, device=dev)).view(-1, 1, 1) * rn()
        ts = torch.linspace(1.0, sde.t_eps, steps + 1, device=dev)
        traj = []
        for i in range(steps):
            t, dt = ts[i].expand(B), (ts[i] - ts[i + 1]).item()
            if corrector:                                         # annealed Langevin (r = snr)
                s = -self.zhat(x, xm, t, cond, y) / sde.sigma(t).view(-1, 1, 1)
                eps = 2 * (sde.r * sde.sigma(t)).view(-1, 1, 1) ** 2
                x = x + eps * s + (2 * eps).sqrt() * rn()
            s = -self.zhat(x, xm, t, cond, y) / sde.sigma(t).view(-1, 1, 1)
            g = sde.g(t).view(-1, 1, 1)
            mean = x - (sde.gamma * (y - x) - g ** 2 * s) * dt   # reverse Euler-Maruyama predictor
            x = mean + g * math.sqrt(dt) * rn() if i < steps - 1 else mean   # last step: noise-free mean
            if trajectory:
                traj.append(self.latnorm.denorm(mean, "target"))
        out = self.latnorm.denorm(x, "target")
        return (out, traj) if trajectory else out
