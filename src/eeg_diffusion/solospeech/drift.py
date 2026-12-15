"""Drifting-model generator (DriftSE, Xu et al. 2026; Drifting Models, Deng et al. 2026) in place of DDIM.

Only the diffusion part of the SoloSpeech extractor changes; DAC (encoder + decoder), NODE_V2, the conditioner and
the uDiT network stay as in `proposed`, and training starts from its trained weights (best_sisdr.pt, EMA).

Generator (one step, NFE = 1; DriftSE's conditional variant x = f(eps, y)):
    x_hat = f_theta(eps, z_mix, C) = -uDiT(eps, z_mix, t = T - 1, C)          eps ~ N(0, I), (B, T, 1024)
  At t = T - 1 the schedule has alpha_bar = 0, so DDIM's x0 estimate is exactly -v_hat: f_theta starts as the
  trained model's first DDIM step, and the drift training then turns it into a one-step generator.

Drifting field in the standardised DAC latent space, frame-wise, per window (all 1024-d frames of a window):
    positives  Z+ = frames of that window's clean attended target z_y
    negatives  Z- = the generated frames of the same window (itself included, so V = 0 exactly when the
                    generated frames equal the target frames: the equilibrium of eq. 3)
    V(x) = sum_tau [ sum_j softmax_j(-d(x, y+_j) / tau) y+_j  -  sum_k softmax_k(-d(x, y-_k) / tau) y-_k ]
    d(x, y) = ||x - y||_2 / sqrt(1024),  tau in {0.1, 0.5, 1.0}        (kernel exp(-d / tau), DriftSE eq. 7-8)
  Per-window sets (not frames pooled over the batch as in DriftSE) keep the field conditional: each window is
  pulled towards ITS attended talker, which is the whole point in TSE.
Loss (DriftSE eq. 9):  L = mean || x_hat - sg(x_hat + V(x_hat)) ||^2
"""
import torch

from .model import Extractor

TAUS = (0.1, 0.5, 1.0)


def drifting_field(x, pos, taus=TAUS):
    """x (B, T, D) generated frames, pos (B, T, D) target frames of the same windows -> V (B, T, D)."""
    scale = x.shape[-1] ** 0.5
    d_pos = torch.cdist(x, pos) / scale                          # (B, T, T)
    d_neg = torch.cdist(x, x) / scale
    v = torch.zeros_like(x)
    for tau in taus:
        w_pos = torch.softmax(-d_pos / tau, -1)
        w_neg = torch.softmax(-d_neg / tau, -1)
        v = v + w_pos @ pos - w_neg @ x
    return v


class DriftExtractor(Extractor):
    def generate(self, xm, cond, eps):
        t = torch.full((xm.shape[0],), self.diff.T - 1, device=xm.device, dtype=torch.long)
        return -self.net(eps, xm, t, cond).float()

    def loss(self, z_mix, z_tgt, feats, cue=None):
        x0, xm = self.latnorm.norm(z_tgt, "target"), self.latnorm.norm(z_mix, "mix")
        x = self.generate(xm, self.cond(feats, x0.shape[1], cue), torch.randn_like(x0))
        with torch.no_grad():
            target = x + drifting_field(x.detach(), x0.float())
        return ((x - target) ** 2).mean()

    @torch.no_grad()
    def sample(self, z_mix, feats, steps=1, cue=None, generator=None, trajectory=False):
        xm = self.latnorm.norm(z_mix, "mix")
        eps = torch.randn(xm.shape, generator=generator, device=xm.device)
        return self.latnorm.denorm(self.generate(xm, self.cond(feats, xm.shape[1], cue), eps), "target")


@torch.no_grad()
def drift_check():
    """V vanishes when the generated frames equal the targets' distribution (here: identical sets, far apart)."""
    pos = torch.randn(2, 50, 16) * 3
    v_same = drifting_field(pos.clone(), pos)
    v_far = drifting_field(pos + 10, pos)
    print(f"|V| identical sets {v_same.norm(dim=-1).mean():.3f}, shifted sets {v_far.norm(dim=-1).mean():.3f}")


if __name__ == "__main__":
    drift_check()
