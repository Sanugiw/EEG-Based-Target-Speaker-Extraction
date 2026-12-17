"""Frozen front end and back end, reused unchanged from the SoloSpeech baseline.

  DAC 16 kHz encoder, 12-codebook RVQ, decoder      (frozen_dac, pretrained weights)
  NODE_V2 features                                  (cached whole-trial run of the frozen encoder, sha256-checked)
  causal 64 -> 50 Hz resampler + conditioner MLP    (fitted weights from the baseline checkpoint, EMA namespace)
  transport chart N                                 (the baseline's training-set target statistics)

None of these are submodules of the trainable model, so a parent .train() cannot switch them out of eval mode.
"""
import torch
import torch.nn.functional as F

from ..solospeech.conditioning import Conditioner
from ..solospeech.frozen import ROOT, freeze, frozen_dac, param_digest, sha256


class Chart:
    """N(z) = (z - mu) / sigma with the baseline's target statistics (sigma floor 1e-8**0.5 as fitted)."""

    def __init__(self, stats, device):
        self.mu = stats["target"]["mean"].view(1, -1, 1).to(device)
        self.sigma = stats["target"]["std"].view(1, -1, 1).to(device)

    def norm(self, z):
        return (z - self.mu) / self.sigma

    def denorm(self, x):
        return x * self.sigma + self.mu


class FrontEnd:
    def __init__(self, cfg, base, device="cuda"):
        self.device = device
        path = ROOT / cfg["paths"]["conditioner_ckpt"]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mcfg, dcfg = ck["cfg"]["model"], ck["cfg"]["data"]
        if mcfg["cond"] != "e_ear_haz":
            raise ValueError(f"{path}: conditioner mode {mcfg['cond']}, expected e_ear_haz")
        self.cond = Conditioner(mcfg["cond"], mcfg["hidden_dim"], mcfg["eeg_dim"], dcfg["node_fs"], dcfg["latent_fs"])
        sd = {k[len("cond."):]: v for k, v in ck["ema"].items() if k.startswith("cond.")}
        self.cond.load_state_dict(sd, strict=True)                    # raises on any missing / unexpected / shape
        self.cond = freeze(self.cond.to(device))
        self.dac = frozen_dac(device)
        self.dac.dac.quantizer.quantizer_dropout = 0.0
        freeze(self.dac)
        self.chart = Chart(ck["stats"], device)
        self.meta = dict(conditioner_ckpt=str(path.relative_to(ROOT)), conditioner_sha256=sha256(path),
                         conditioner_epoch=ck["epoch"], conditioner_keys=len(sd), dac_delay=int(self.dac.delay),
                         node_ckpt=base["paths"]["node_ckpt"])
        self.digests = self.digest()

    def digest(self):
        return dict(dac=param_digest(self.dac.dac), conditioner=param_digest(self.cond))

    def check_frozen(self):
        assert self.digest() == self.digests, "a frozen module changed"
        assert not self.cond.training and not self.dac.dac.training

    def trainable_counts(self):
        return {"dac(enc+rvq+dec)": sum(p.numel() for p in self.dac.parameters() if p.requires_grad),
                "conditioner(resampler+mlp)": sum(p.numel() for p in self.cond.parameters() if p.requires_grad),
                "node_v2": 0}

    # ------------------------------------------------------------ fixed inputs (no grad)
    @torch.no_grad()
    def encode(self, wav):                                            # (B, N) -> raw pre-RVQ latent (B, 1024, T)
        return self.dac.encode(wav.float())

    @torch.no_grad()
    def condition(self, feats, T):
        """feats (B, F, 66) NODE_V2 [e, ear logit, hazard logit] at 64 Hz -> c (B, T, 256), p_switch (B, T)."""
        c = self.cond(feats.float(), T)
        idx = self.cond.causal_index(feats.shape[1], feats.device)[-T:]
        return c, torch.sigmoid(feats[:, idx, 65].float())            # cache holds logits (verified in audit)

    # ------------------------------------------------------------ predicted latent (gradients flow, weights frozen)
    def decode_grad(self, z, length):
        """Hard 12-codebook RVQ (the codec's own straight-through) + decoder + the 8-sample alignment, differentiable."""
        return self.dac.decode_grad(z, length)

    @torch.no_grad()
    def decode(self, z, length):
        return self.dac.decode(z.float(), length)

    def quantize(self, z):
        return self.dac.dac.quantizer(z, 12)[0]
