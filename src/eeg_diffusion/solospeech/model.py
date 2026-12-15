"""EEG-conditioned latent diffusion extractor: conditioner + uDiT + v-diffusion, on standardised DAC latents."""
import torch
import torch.nn as nn

from .conditioning import Conditioner
from .diffusion import VDiffusion
from .losses import v_loss
from .udit import UDiT


class LatentNorm(nn.Module):
    """Per-channel standardisation with training-set statistics (separate for mixture and target latents)."""

    def __init__(self, stats):
        super().__init__()
        for k in ("mix", "target"):
            self.register_buffer(f"{k}_mean", stats[k]["mean"].view(1, -1, 1).clone())
            self.register_buffer(f"{k}_std", stats[k]["std"].view(1, -1, 1).clone())

    def norm(self, z, kind):                                    # (B, D, T) -> (B, T, D)
        return ((z - getattr(self, f"{kind}_mean")) / getattr(self, f"{kind}_std")).transpose(1, 2)

    def denorm(self, x, kind):                                  # (B, T, D) -> (B, D, T)
        return x.transpose(1, 2) * getattr(self, f"{kind}_std") + getattr(self, f"{kind}_mean")


class Extractor(nn.Module):
    def __init__(self, cfg, stats):
        super().__init__()
        m, d = cfg["model"], cfg["data"]
        self.cond = Conditioner(m["cond"], m["hidden_dim"], m["eeg_dim"], d["node_fs"], d["latent_fs"])
        self.net = UDiT(**m)
        self.latnorm = LatentNorm(stats)
        self.diff = VDiffusion(**cfg["diffusion"])

    def loss(self, z_mix, z_tgt, feats, cue=None):
        """z_mix, z_tgt (B, 1024, T) raw DAC latents -> MSE of the predicted velocity."""
        x0, xm = self.latnorm.norm(z_tgt, "target"), self.latnorm.norm(z_mix, "mix")
        B, T, _ = x0.shape
        t = torch.randint(0, self.diff.T, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        v = self.net(self.diff.add_noise(x0, eps, t), xm, t, self.cond(feats, T, cue))
        return v_loss(v, self.diff.velocity(x0, eps, t))

    @torch.no_grad()
    def sample(self, z_mix, feats, steps, cue=None, generator=None, trajectory=False):
        xm = self.latnorm.norm(z_mix, "mix")
        cond = self.cond(feats, xm.shape[1], cue)
        out = self.diff.sample(lambda x, t: self.net(x, xm, t, cond).float(), xm.shape, steps, generator,
                               xm.device, trajectory)
        if trajectory:
            x, traj = out
            return self.latnorm.denorm(x, "target"), [self.latnorm.denorm(x0, "target") for x0 in traj]
        return self.latnorm.denorm(out, "target")
