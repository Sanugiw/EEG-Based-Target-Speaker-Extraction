"""Models and losses of SAGE-TRUST.

  * SAGE blocks      -- copied unchanged from src/sage/sage.ipynb ("paper-faithful" EEG-only SAGE):
                        SAGEFeatureExtractor -> SoftLatencyAlignment -> SwitchAwareGate (soft gate + local diffusion)
  * SAGE.embed       -- TRUST stage-1 EEG embedding z = F_theta(eeg): the SAME feature extractor + latency alignment,
                        plus one 1x1 conv projection to D=48 (only created when embed_dim is given)
  * AudioEncoder     -- H_psi of the paper (supplementary Table S2): mel -> (B, D, T_a)
  * sim / nce_loss   -- Eq. 1 / Eq. 2: time-averaged cosine similarity, attended-stream negatives
  * confidence()     -- Eq. 3-6 adapted to the gate: window weight |w| and (possibly flipped) left/right target
  * sage_loss        -- notebook loss (BCE gate + switch-aware TV + uncertainty-weighted smoothness) with an optional
                        per-window weight / target override for the confidence-weighted objective
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ============================================================================ SAGE (copied from the notebook)
class SAGEFeatureExtractor(nn.Module):
    def __init__(self, in_channels, feature_dim, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, feature_dim, kernel_size=5, dilation=2, padding=4, bias=False), nn.BatchNorm1d(feature_dim),
            nn.GELU(), nn.Dropout(dropout))

    def forward(self, eeg):
        return self.network(eeg)


class SoftLatencyAlignment(nn.Module):
    def __init__(self, feature_dim, max_shift):
        super().__init__()
        self.max_shift = max_shift
        self.shift_predictor = nn.Sequential(nn.Conv1d(feature_dim, 32, kernel_size=3, padding=1), nn.GELU(),
                                             nn.Conv1d(32, 2 * max_shift + 1, kernel_size=1))

    def forward(self, features):
        weights = torch.softmax(self.shift_predictor(features), dim=1)
        r = self.max_shift
        neighborhood = F.pad(features, (r, r), mode="replicate").unfold(-1, 2 * r + 1, 1).flip(-1)
        return (neighborhood * weights.permute(0, 2, 1).unsqueeze(1)).sum(dim=-1), weights


class SwitchAwareGate(nn.Module):
    def __init__(self, feature_dim, hidden_dim, tau0, lambda_temperature, dropout, diffusion_radius,
                 diffusion_center_chunk, peak_threshold, sigma_min, sigma_max):
        super().__init__()
        self.tau0, self.lambda_temperature = tau0, lambda_temperature
        self.diffusion_radius, self.diffusion_center_chunk = diffusion_radius, diffusion_center_chunk
        self.peak_threshold, self.sigma_min, self.sigma_max = peak_threshold, sigma_min, sigma_max
        self.temporal_model = nn.Sequential(nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1), nn.GELU(),
                                            nn.Dropout(dropout))
        self.alpha_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.switch_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.sigma_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def switch_centers(self, p_switch):
        d = p_switch.detach()
        return (d >= self.peak_threshold) & (d >= F.max_pool1d(d, kernel_size=3, stride=1, padding=1))

    def diffuse(self, gate_temp, p_switch, sigma):
        radius, length = self.diffusion_radius, gate_temp.shape[-1]
        offsets = torch.arange(-radius, radius + 1, device=gate_temp.device, dtype=gate_temp.dtype)
        pos_off = torch.arange(-radius, radius + 1, device=gate_temp.device, dtype=torch.long)
        neighborhoods = F.pad(gate_temp, (radius, radius), mode="replicate").unfold(-1, 2 * radius + 1, 1)
        centers = torch.nonzero(self.switch_centers(p_switch)[:, 0], as_tuple=False)
        accumulated, coverage = torch.zeros_like(gate_temp), torch.zeros_like(gate_temp)
        flat_acc, flat_cov = accumulated.view(-1), coverage.view(-1)
        for start in range(0, centers.shape[0], self.diffusion_center_chunk):
            sel = centers[start:start + self.diffusion_center_chunk]
            b, t = sel[:, 0], sel[:, 1]
            kernels = torch.exp(-0.5 * (offsets[None] / sigma[b, 0, t][:, None]) ** 2)
            kernels = kernels / kernels.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            positions = t[:, None] + pos_off[None]
            valid = (positions >= 0) & (positions < length)
            positions = positions.clamp(0, length - 1)
            smoothed = (neighborhoods[b[:, None], 0, positions] * kernels[:, None]).sum(dim=-1) * valid.to(gate_temp.dtype)
            idx = (b[:, None] * length + positions).reshape(-1)
            flat_acc = flat_acc.scatter_add(0, idx, smoothed.reshape(-1))
            flat_cov.scatter_add_(0, idx, valid.to(flat_cov.dtype).reshape(-1))
        accumulated, coverage = flat_acc.view_as(gate_temp), flat_cov.view_as(gate_temp)
        return torch.where(coverage > 0, accumulated / coverage.clamp_min(1.0), gate_temp).clamp(0.0, 1.0)

    def forward(self, aligned):
        hidden = self.temporal_model(aligned)
        alpha, switch_logits = self.alpha_head(hidden), self.switch_head(hidden)
        p_switch = torch.sigmoid(switch_logits)
        temperature = self.tau0 + self.lambda_temperature * p_switch
        gate_temp = torch.sigmoid(alpha / temperature)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.sigma_head(hidden))
        return dict(gate=self.diffuse(gate_temp, p_switch, sigma), gate_temp=gate_temp, alpha=alpha,
                    switch_logits=switch_logits, p_switch=p_switch, temperature=temperature, sigma=sigma)


class SAGE(nn.Module):
    """EEGOnlySAGE of the notebook. embed_dim adds the TRUST projection head; freeze_encoder() makes the
    feature extractor + latency alignment (+ projection) the frozen F_theta of TRUST stage 2."""

    def __init__(self, cfg, in_channels=C.N_CH, embed_dim=None):
        super().__init__()
        self.feature_extractor = SAGEFeatureExtractor(in_channels, cfg.feature_dim, cfg.dropout)
        self.latency_alignment = SoftLatencyAlignment(cfg.feature_dim, cfg.max_shift)
        self.proj = nn.Conv1d(cfg.feature_dim, embed_dim, 1) if embed_dim else None
        self.gating = SwitchAwareGate(cfg.feature_dim, cfg.gate_hidden, cfg.tau0, cfg.lambda_temp, cfg.dropout,
                                      cfg.diffusion_radius, cfg.diffusion_center_chunk, cfg.diffusion_peak_threshold,
                                      cfg.sigma_min, cfg.sigma_max)
        self.frozen = False

    def encoder_modules(self):
        return [m for m in (self.feature_extractor, self.latency_alignment, self.proj) if m is not None]

    def freeze_encoder(self):
        self.frozen = True
        for m in self.encoder_modules():
            for p in m.parameters():
                p.requires_grad = False
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:                         # frozen F_theta: BatchNorm statistics must not move
            for m in self.encoder_modules():
                m.eval()
        return self

    def encode(self, eeg):
        """aligned EEG features (B, 64, T): what the gate reads."""
        if self.frozen:
            with torch.no_grad():
                return self.latency_alignment(self.feature_extractor(eeg))[0]
        return self.latency_alignment(self.feature_extractor(eeg))[0]

    def embed(self, eeg):
        """TRUST EEG embedding z (B, D, T)."""
        return self.proj(self.encode(eeg))

    def forward(self, eeg):
        aligned = self.encode(eeg)
        out = self.gating(aligned)
        out["aligned"] = aligned
        return out


# ============================================================================ TRUST audio side
class AudioEncoder(nn.Module):
    """H_psi (Table S2): 3 x [Conv2d-GroupNorm-GELU-MaxPool(2,1)] -> mean over mel -> 2 x dilated residual Conv1d
    block -> Linear-GELU-LayerNorm. (B, 80, Ta) log-mel -> (B, D, Ta)."""

    def __init__(self, dim=48, mel_bins=C.MEL_BINS):
        super().__init__()
        chans, layers, cin = (32, 64, 128), [], 1
        for c in chans:
            layers += [nn.Conv2d(cin, c, 3, padding=1), nn.GroupNorm(c // 4, c), nn.GELU(), nn.MaxPool2d((2, 1))]
            cin = c
        self.spectral = nn.Sequential(*layers)
        self.temporal = nn.ModuleList([nn.Sequential(
            nn.Conv1d(128, 128, 5, dilation=d, padding=2 * d), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128)) for d in (1, 2)])
        self.out = nn.Sequential(nn.Linear(128, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, mel):
        x = self.spectral(mel[:, None]).mean(dim=2)                  # (B, 128, Ta)
        for block in self.temporal:
            x = F.gelu(x + block(x))
        return self.out(x.transpose(1, 2)).transpose(1, 2)


def sim(z, a):
    """Eq. 1: cosine similarity averaged over time. z (B, D, T); a (B, D, Ta) is linearly resampled to T.
    Also works with a (B, K, D, Ta): -> (B, K)."""
    t = z.shape[-1]
    if a.dim() == 4:
        b, k = a.shape[:2]
        a = F.interpolate(a.flatten(0, 1), size=t, mode="linear", align_corners=False).view(b, k, -1, t)
        return (F.normalize(z, dim=1)[:, None] * F.normalize(a, dim=2)).sum(2).mean(-1)
    a = F.interpolate(a, size=t, mode="linear", align_corners=False)
    return (F.normalize(z, dim=1) * F.normalize(a, dim=1)).sum(1).mean(-1)


def nce_loss(z, a_pos, a_neg, tau):
    """Eq. 2: -log e^{s(z,a+)/tau} / (e^{s(z,a+)/tau} + sum_j e^{s(z,a-_j)/tau}); negatives = other windows of the
    same listen's attended stream (data.Windows.negatives)."""
    logits = torch.cat([sim(z, a_pos)[:, None], sim(z, a_neg)], dim=1) / tau
    return F.cross_entropy(logits.float(), torch.zeros(len(z), dtype=torch.long, device=z.device))


def confidence(delta, y, kappa, mode):
    """Stage-2 weighting. delta = s(z,a_att) - s(z,a_ign) per window (B,); y = left/right gate target (B,1,T).
    Returns (target, weight (B,1,1)).
      none   : every window counts fully, true label                      (two-stage, no confidence weighting)
      pos    : w = tanh(kappa*delta) clamped at 0, true label              ("Pos-only tanh CW")
      posneg : weight |w|; where w < 0 the target becomes the IGNORED ear  ("Pos+neg tanh CW" = TRUST-TSE, Eq. 5-6)
    """
    w = torch.tanh(kappa * delta)[:, None, None]
    if mode == "none":
        return y, torch.ones_like(w)
    if mode == "pos":
        return y, w.clamp_min(0.0)
    if mode == "posneg":
        return torch.where(w < 0, 1.0 - y, y), w.abs()
    raise ValueError(mode)


# ============================================================================ SAGE loss + uncertainty
@contextmanager
def dropout_sampling(module):
    was = module.training
    module.eval()
    for layer in module.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()
    try:
        yield
    finally:
        module.train(was)


def estimate_gate_uncertainty(model, eeg, passes):
    samples = []
    with dropout_sampling(model), torch.no_grad():
        for _ in range(passes):
            samples.append(model(eeg)["gate"])
    samples = torch.stack(samples)
    var = samples.var(dim=0, unbiased=False)
    return samples.mean(dim=0), (var / var.amax(dim=-1, keepdim=True).clamp_min(1e-8)).detach()


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def sage_loss(output, target, valid, uncertainty, cfg, weight=None):
    """Notebook sage_loss. target (B,1,T) is the gate target (true or CW-flipped); weight (B,1,1) multiplies the
    gate BCE only (the TV / uncertainty regularisers are SAGE's own and stay unweighted)."""
    gate, p_sw = output["gate"].float(), output["p_switch"].float()
    bce = F.binary_cross_entropy(gate, target.float(), reduction="none")
    if weight is not None:
        bce = bce * weight
    gate_loss = masked_mean(bce, valid)
    dg = torch.abs(gate[..., 1:] - gate[..., :-1])
    pair = valid[..., 1:] * valid[..., :-1]
    tv = masked_mean((1.0 - cfg.beta_switch * p_sw[..., 1:]) * dg, pair)
    unc = masked_mean(uncertainty[..., 1:] * dg, pair)
    total = gate_loss + cfg.gamma_tv * tv + cfg.gamma_unc * unc
    return total, dict(loss=total, gate=gate_loss, tv=tv, uncertainty=unc)
