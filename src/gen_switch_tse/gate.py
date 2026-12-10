"""EEG branch and switch-aware gate (spec eqs. 3-8 and 12, section 6).

    eeg (B, 62, T128 + margins)
      -> latency alignment     e'(t) = sum_k w_k(t) e(t + s_k), s_k on a grid in [-D, D], softmax w predicted per
                               time step (ALIGN_AT = "eeg": raw EEG before the encoder, as in the spec / SAGE;
                               "feat": on the 50 Hz encoder features, the cheaper alternative of section 6)
      -> NODE_V2 encoder       the code base's causal EEG encoder (src/NODE_V2): subject adapter, spatial filters,
                               causal multi-resolution temporal convs, fast GRU -> e(t) 64-d at 64 Hz, plus its slow
                               branch -> hazard h(t). Initialised from a NODE_V2 checkpoint, fine-tuned here.
                               Resampled to 50 Hz: z(t) = [e(t), h(t)]
      -> cross-attention       m_i = CrossAttn(Q = z, K = V = F_i), i = 1, 2, shared weights, banded in time
                               (frame t sees candidate frames t - 2 s .. t + 0.5 s)
      -> switch head           causal GRU, run on [q, m1, m2] AND [q, m2, m1] with shared weights:
                               alpha = a(h12) - a(h21)       (antisymmetric: swapping the candidates flips the sign,
                                                              so alpha is about content, not the separator slot)
                               p_sw  = sigmoid(s(h12) + s(h21))   (symmetric)
      -> soft gate             tau = tau0 + lambda p_sw ; g_raw = sigmoid(alpha / tau) ;
                               g = (1 - w) g_raw + w (gaussian_sigma * g_raw), w = bumps (width sigma, learnable)
                               centred at detected peaks of p_sw  (Smooth of eq. 7)
    MC-dropout: K stochastic passes of the whole branch, u(t) = 4 Var_k g^(k)(t) in [0, 1].

g(t) is P(candidate 1 is attended); C(t) = g F1 + (1 - g) F2 is formed in model.py.
"""
import importlib
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

_NAMES = ("config", "data", "model")
_NODE = {}


def node_modules():
    """NODE_V2's (config, model) modules, imported from its folder without clobbering this folder's modules."""
    if not _NODE:
        saved = {k: sys.modules.pop(k) for k in _NAMES if k in sys.modules}
        sys.path.insert(0, str(C.NODE_DIR))
        try:
            _NODE["config"] = importlib.import_module("config")
            _NODE["model"] = importlib.import_module("model")
        finally:
            sys.path.remove(str(C.NODE_DIR))
            for k in _NAMES:
                sys.modules.pop(k, None)
            sys.modules.update(saved)
    return _NODE["config"], _NODE["model"]


def build_node_encoder(load=True):
    """NODE_V2 Encoder (side-blind: the candidates have no side) with the weights of C.NODE_RUN."""
    nc, nm = node_modules()
    path = C.NODE_CKPT / C.NODE_RUN / f"stage{C.NODE_STAGE}_best.pt"
    kind = dict(time="conv", switch="fs")
    sd = None
    if load and path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        kind = dict(time=ck["time"], switch=ck["switch"])
        sd = {k[4:]: v for k, v in ck["model"].items() if k.startswith("enc.") and not k.startswith("enc.ear.")}
    enc = nm.Encoder(C.N_SUBJECTS, kind["time"], kind["switch"], side="blind")
    if sd is not None:
        enc.load_state_dict(sd)
        print(f"[eeg] NODE_V2 encoder from {path.relative_to(C.ROOT)} ({kind['time']} + {kind['switch']})")
    elif load:
        print(f"[warn] {path} missing: NODE_V2 encoder starts from scratch")
    return enc


def resample(x, n):
    """(B, T, D) -> (B, n, D), linear (frame centres)."""
    return F.interpolate(x.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)


# ================================================================ latency alignment (eq. 3)
class SoftShift(nn.Module):
    """x (B, Ch, T + 2M) with M = D frames of context on each side -> (B, Ch, T), weights (B, K, T).

    out(t) = sum_k w_k(t) x(t + s_k), s_k = -D, -D + step, ..., D (s_k = -Delta in the spec's notation). The weights
    start peaked at s = 0, so the pretrained encoder initially sees unshifted EEG."""

    def __init__(self, n_in, fs, step):
        super().__init__()
        self.M = int(round(C.ALIGN_D_S * fs)) // step * step
        self.shifts = list(range(-self.M, self.M + 1, step))
        self.net = nn.Sequential(nn.Conv1d(n_in, 32, 9, padding=4), nn.GELU(), nn.Dropout(C.DROPOUT),
                                 nn.Conv1d(32, len(self.shifts), 1))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[len(self.shifts) // 2] = 4.0

    def forward(self, x):
        M = self.M
        T = x.shape[-1] - 2 * M
        w = torch.softmax(self.net(x)[..., M:M + T], 1)
        out = 0
        for k, s in enumerate(self.shifts):
            out = out + w[:, k:k + 1] * x[..., M + s:M + s + T]
        return out, w


# ================================================================ cross-attention (eq. 5)
def band_mask(T, device):
    back, fwd = int(C.ATT_BACK_S * C.FS), int(C.ATT_FWD_S * C.FS)
    t = torch.arange(T, device=device)
    d = t[None, :] - t[:, None]                                 # key - query
    return (d >= -back) & (d <= fwd)


class CrossAttn(nn.Module):
    def __init__(self):
        super().__init__()
        d = C.D_ATT
        self.q = nn.Linear(d, d)
        self.kv = nn.Sequential(nn.LayerNorm(C.SSL_DIM), nn.Linear(C.SSL_DIM, 2 * d))
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, z, f, mask):                              # z (B, T, d), f (B, T, SSL_DIM) -> (B, T, d)
        B, T, d = z.shape
        H = C.ATT_HEADS

        def heads(x):
            return x.view(B, T, H, d // H).transpose(1, 2)

        k, v = self.kv(f).chunk(2, -1)
        a = F.scaled_dot_product_attention(heads(self.q(z)), heads(k), heads(v), attn_mask=mask,
                                           dropout_p=C.DROPOUT if self.training else 0.0)
        return self.norm(z + self.drop(self.o(a.transpose(1, 2).reshape(B, T, d))))


# ================================================================ switch head (eq. 6)
class SwitchHead(nn.Module):
    def __init__(self):
        super().__init__()
        d, h = C.D_ATT, C.D_HEAD
        self.inp = nn.Sequential(nn.Linear(3 * d, h), nn.GELU(), nn.Dropout(C.DROPOUT))
        self.gru = nn.GRU(h, h, batch_first=True)
        self.a, self.s = nn.Linear(h, 1), nn.Linear(h, 1)

    def forward(self, q, m1, m2):
        x = torch.cat([torch.cat([q, m1, m2], -1), torch.cat([q, m2, m1], -1)], 0)
        h, _ = self.gru(self.inp(x))
        h12, h21 = h.chunk(2, 0)
        alpha = (self.a(h12) - self.a(h21))[..., 0]
        p_sw = torch.sigmoid((self.s(h12) + self.s(h21))[..., 0])
        return alpha, p_sw


# ================================================================ soft gate (eq. 7)
class SoftGate(nn.Module):
    def __init__(self):
        super().__init__()
        inv_sp = lambda y: math.log(math.expm1(y))
        self.raw_tau0 = nn.Parameter(torch.tensor(inv_sp(C.TAU0)))
        self.raw_lam = nn.Parameter(torch.tensor(inv_sp(C.LAMBDA_TAU)))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(C.SMOOTH_SIGMA_S)))
        self.R = int(C.SMOOTH_MAX_S * C.FS)
        self.r_peak = int(C.PEAK_RADIUS_S * C.FS)

    def kernel(self):
        k = torch.arange(-self.R, self.R + 1, device=self.log_sigma.device).float() / C.FS
        return torch.exp(-0.5 * (k / self.log_sigma.exp()) ** 2)

    def forward(self, alpha, p_sw):
        tau = F.softplus(self.raw_tau0) + F.softplus(self.raw_lam) * p_sw
        g_raw = torch.sigmoid(alpha / tau)
        ker = self.kernel()
        g_s = F.conv1d(F.pad(g_raw[:, None], (self.R, self.R), mode="replicate"), (ker / ker.sum()).view(1, 1, -1))
        with torch.no_grad():
            r = self.r_peak
            local_max = F.max_pool1d(F.pad(p_sw[:, None], (r, r), value=-1.0), 2 * r + 1, stride=1)[:, 0]
            peaks = ((p_sw >= local_max) & (p_sw > C.PEAK_THR)).float()
        w = F.conv1d((peaks * p_sw)[:, None], ker.view(1, 1, -1), padding=self.R)[:, 0].clamp(0, 1)
        g = (1 - w) * g_raw + w * g_s[:, 0]
        return g, g_raw, tau


# ================================================================ the branch
class EEGBranch(nn.Module):
    """forward(eeg_ctx, subj, f1, f2) -> dict(alpha, p_sw, g, g_raw, tau, z).

    eeg_ctx (B, 62, Te) covers [o - WARMUP - D, o + T_out + D] at 128 Hz, f1/f2 (B, T, SSL_DIM) cover [o, o + T_out]
    at 50 Hz. Output frames = T."""

    def __init__(self, load_node=True):
        super().__init__()
        self.enc = build_node_encoder(load_node)
        if C.ALIGN_AT == "eeg":
            self.align = SoftShift(C.N_CH, C.EEG_FS, C.ALIGN_STEP_EEG)
        else:
            self.align = SoftShift(65, C.FS, C.ALIGN_STEP_FEAT)
        fs = C.EEG_FS if C.ALIGN_AT == "eeg" else C.FS
        assert self.align.M == round(C.ALIGN_D_S * fs), "ALIGN_D_S * rate must be a multiple of the shift step"
        self.z_in = nn.Sequential(nn.LayerNorm(65), nn.Linear(65, C.D_ATT))
        self.xattn = CrossAttn()
        self.head = SwitchHead()
        self.gate = SoftGate()
        self.n_warm = int(C.EEG_WARMUP_S * C.NODE_FS)

    def eeg_features(self, eeg_ctx, subj, T):
        """-> z (B, T, 65) = [e(t), h(t)] at 50 Hz over the output span, after latency alignment."""
        if C.ALIGN_AT == "eeg":
            x, _ = self.align(eeg_ctx)                         # (B, 62, warm + out) at 128 Hz
            out = self.enc(x, subj)
            z = torch.cat([out["e_full"], out["haz_full"][..., None]], -1)[:, self.n_warm:]
            return resample(z, T)
        out = self.enc(eeg_ctx, subj)                           # [o - warm - D, o + out + D]
        z = torch.cat([out["e_full"], out["haz_full"][..., None]], -1)[:, self.n_warm:]   # [o - D, o + out + D]
        aligned, _ = self.align(resample(z, T + 2 * self.align.M).transpose(1, 2))
        return aligned.transpose(1, 2)

    def forward(self, eeg_ctx, subj, f1, f2):
        T = f1.shape[1]
        q = self.z_in(self.eeg_features(eeg_ctx, subj, T))
        mask = band_mask(T, q.device)
        m1, m2 = self.xattn(q, f1, mask), self.xattn(q, f2, mask)
        alpha, p_sw = self.head(q, m1, m2)
        g, g_raw, tau = self.gate(alpha, p_sw)
        return dict(alpha=alpha, p_sw=p_sw, g=g, g_raw=g_raw, tau=tau)


@torch.no_grad()
def mc_uncertainty(branch, eeg_ctx, subj, f1, f2, K=C.MC_K):
    """Eq. 12: K passes with dropout on -> u (B, T) = 4 Var_k g^(k) in [0, 1], and the mean gate."""
    was = branch.training
    branch.train()
    gs = torch.stack([branch(eeg_ctx, subj, f1, f2)["g"] for _ in range(K)])
    branch.train(was)
    return (4 * gs.var(0, unbiased=False)).clamp(0, 1), gs.mean(0)


# ================================================================ losses of Stage 2 (section 8)
def switch_triangles(lab):
    """lab (B, T) in {-1, 0, 1} at 50 Hz -> soft switch target in [0, 1]: triangles of +-SWITCH_R_S at markers."""
    sw = ((lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)).float()
    sw = F.pad(sw, (1, 0))
    R = int(C.SWITCH_R_S * C.FS)
    ker = (1 - torch.arange(-R, R + 1, device=lab.device).abs() / R).clamp_min(0).float()
    return F.conv1d(sw[:, None], ker.view(1, 1, -1), padding=R)[:, 0].clamp(max=1)


def gate_losses(out, y, known, lab, u):
    """L_AAD (BCE of alpha vs the attended slot), L_sw (p_sw vs switch triangles; an addition: the spec leaves p_sw
    unsupervised), L_tv-sw (gate total variation relaxed near predicted switches), L_smooth (u-weighted R(g))."""
    alpha, p_sw, g = out["alpha"], out["p_sw"], out["g"]
    l_aad = F.binary_cross_entropy_with_logits(alpha[known], y[known]) if known.any() else alpha.sum() * 0
    with torch.autocast("cuda", enabled=False):
        l_sw = F.binary_cross_entropy(p_sw.float().clamp(1e-4, 1 - 1e-4), switch_triangles(lab))
    l_tv = ((1 - C.BETA_TV * p_sw[:, 1:].detach()) * (g[:, 1:] - g[:, :-1]).abs()).sum(1).mean() / C.FS
    n = int(C.SMOOTH_WIN_S * C.FS)
    g_avg = F.avg_pool1d(F.pad(g[:, None], (n, n), mode="replicate"), 2 * n + 1, stride=1)[:, 0]
    l_smooth = (u * (g - g_avg) ** 2).mean()
    acc = ((g > 0.5).float() == y)[known].float().mean().item() if known.any() else float("nan")
    return dict(aad=l_aad, sw=l_sw, tv=l_tv, smooth=l_smooth), acc
