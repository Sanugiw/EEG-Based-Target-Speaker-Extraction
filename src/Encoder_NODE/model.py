"""Encoder_NODE model: conv front-end + two-speed neural CDE EEG encoder, speech tower, matcher, tracker.

Shapes (B = batch, T = EEG samples at 128 Hz, T64 = T / 2, n0 = INIT_S * 64, T_out = T64 - n0):

    EEG (B, 62, T) --subject adapter--> --ConvFrontEnd--> h (B, D_FEAT, T64)          causal, RF ~0.45 s
    first INIT_S s  --InitState (ODEBrain stage 1)--> z_g (graph of band powers), z_s (noisy temporal)
                    --> z0 = [z_fast0, z_slow0]
    h --> control path X (B, T64, K_CTRL); TwoSpeedCDE integrated by RK4 from the end of the init window:
        dz_f = [(g_f(z_f)+1) * h_f(z_f) - lambda(z_s) z_f] dt + F(z_f) dX          fast: follows the EEG
        dz_a = eps [(g_a(z)+1) * h_a(z) - lambda_a z_a] dt                          slow: reads the fast state
    e = head(z_f) (B, T_out, EMB_DIM) at 64 Hz -> compared with each talker's speech embedding
    slow = z_a    (B, T_out, D_SLOW)           -> tracker (switch probability, reaction speed)

Side-blind by construction: talkers are scored one at a time with Pearson correlation over time (window-
constant cues such as gaze side or alpha lateralization drop out), the tracker only sees the score
difference (swapping the streams flips its sign), and the graph part of z0 is exactly invariant to a
hemisphere swap (mirror-symmetric adjacency + mean pooling over electrodes).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ================================================================ EEG front-end
class ChanNorm(nn.Module):
    """LayerNorm over channels at every time step (causal, unlike normalising over time)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):                                       # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class SubjectAdapter(nn.Module):
    """One 62x62 channel mixing per training subject, identity init (Defossez et al., 2023)."""

    def __init__(self, n_subjects, n_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(n_ch).repeat(n_subjects, 1, 1))

    def forward(self, x, subj):
        return torch.bmm(self.weight[subj], x)


class MultiResCausal(nn.Module):
    """SAASDNet's gated multi-resolution block, made causal: three depthwise temporal convs (short,
    medium, long), mixed by a softmax gate per time step, then a 1x1 conv with a residual projection."""

    SPECS = ((3, 1), (7, 2), (15, 4))                           # (kernel, dilation); longest RF 57 samples

    def __init__(self, c, d_out):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(c, c, k, dilation=d, groups=c) for k, d in self.SPECS)
        self.pads = [(k - 1) * d for k, d in self.SPECS]
        self.gate = nn.Conv1d(3 * c, 3, 1)
        self.pw, self.res = nn.Conv1d(c, d_out, 1), nn.Conv1d(c, d_out, 1)

    def forward(self, x):
        f = [conv(F.pad(x, (p, 0))) for conv, p in zip(self.convs, self.pads)]
        w = torch.softmax(self.gate(torch.cat(f, 1)), 1)        # (B, 3, T)
        return self.pw(sum(w[:, i:i + 1] * f[i] for i in range(3))) + self.res(x)


class ConvFrontEnd(nn.Module):
    """Spatial filters 62 -> N_VIRTUAL, causal multi-resolution convs, 128 -> 64 Hz."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(C.N_CH, C.N_VIRTUAL, 1)
        self.mr = MultiResCausal(C.N_VIRTUAL, C.D_FEAT)
        self.down = nn.Conv1d(C.D_FEAT, C.D_FEAT, 2, stride=2)   # kernel = stride: causal
        self.norm = ChanNorm(C.D_FEAT)
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, x):                                       # (B, 62, T) -> (B, D_FEAT, T / 2)
        return self.drop(self.norm(self.down(F.gelu(self.mr(self.spatial(x))))))


class RawFrontEnd(nn.Module):
    """Option A ("cde_raw"): no channel mixing at all. Every electrode gets its own causal multi-resolution
    temporal filters (depthwise, k3/d1 + k7/d2 + k15/d4 summed with learned per-electrode weights) and its own
    128 -> 64 Hz downsampling. Output keeps the 62 electrodes as 62 separate channels."""

    def __init__(self):
        super().__init__()
        c = C.N_CH
        self.convs = nn.ModuleList(nn.Conv1d(c, c, k, dilation=d, groups=c) for k, d in MultiResCausal.SPECS)
        self.pads = [(k - 1) * d for k, d in MultiResCausal.SPECS]
        self.mix = nn.Parameter(torch.zeros(c, 3))              # per-electrode branch weights (softmax)
        self.down = nn.Conv1d(c, c, 2, stride=2, groups=c)
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, x):                                       # (B, 62, T) -> (B, 62, T / 2)
        w = torch.softmax(self.mix, 1)
        f = sum(w[None, :, i:i + 1] * conv(F.pad(x, (p, 0)))
                for i, (conv, p) in enumerate(zip(self.convs, self.pads)))
        return self.drop(self.down(F.gelu(f) + x))


class ChannelAffine(nn.Module):
    """Per-electrode scale and shift: the raw control path without mixing (LayerNorm over channels would
    subtract the across-electrode mean, i.e. a common-average reference)."""

    def __init__(self, c):
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x):                                       # (B, T, C)
        return x * self.scale + self.shift


# ================================================================ initial state (ODEBrain stage 1)
class InitState(nn.Module):
    """z_g: log band powers per electrode over 0.5 s windows -> GRU per electrode -> 2 graph layers on a
    learnable mirror-symmetric adjacency -> mean over electrodes (invariant to a hemisphere swap).
    z_s: conv on the front-end features of the init window, plus noise during training."""

    def __init__(self, d_feat=C.D_FEAT):
        super().__init__()
        self.register_buffer("mirror", torch.tensor(C.MIRROR_PERM))
        self.register_buffer("hann", torch.hann_window(C.BP_WIN))
        freqs = torch.fft.rfftfreq(C.BP_WIN, 1.0 / C.EEG_FS)
        masks = torch.stack([((freqs >= lo) & (freqs < hi)).float() for lo, hi in C.BP_BANDS])
        self.register_buffer("band_masks", masks / masks.sum(1, keepdim=True).clamp_min(1))
        self.gru = nn.GRU(len(C.BP_BANDS), C.D_NODE, batch_first=True)
        self.adj_raw = nn.Parameter(torch.zeros(C.N_CH, C.N_CH))
        self.gnn = nn.ModuleList(nn.Linear(C.D_NODE, C.D_NODE) for _ in range(2))
        self.to_zg = nn.Linear(C.D_NODE, C.D_ZG)
        self.zs_conv = nn.Sequential(nn.Conv1d(d_feat, 32, 5, padding=2), nn.GELU(), nn.Dropout(C.DROPOUT))
        self.to_zs = nn.Linear(64, C.D_ZS)

    def adjacency(self):
        a = F.softplus(self.adj_raw)
        a = (a + a.T) / 2
        a = (a + a[self.mirror][:, self.mirror]) / 2               # P A P^T = A
        a = a + torch.eye(a.shape[0], device=a.device)
        return a / a.sum(1, keepdim=True)

    def band_power(self, x):                                    # (B, 62, T_init) at 128 Hz
        frames = x.unfold(-1, C.BP_WIN, C.BP_WIN // 2) * self.hann
        power = torch.fft.rfft(frames, dim=-1).abs().pow(2)       # (B, 62, W, bins)
        return torch.log1p(power @ self.band_masks.T)             # (B, 62, W, n_bands)

    def forward(self, x_init, h_init):
        bp = self.band_power(x_init)
        B, n_ch, W, nb = bp.shape
        _, hn = self.gru(bp.reshape(B * n_ch, W, nb))
        node = hn[-1].view(B, n_ch, -1)
        a = self.adjacency()
        for lin in self.gnn:
            node = node + F.gelu(lin(torch.matmul(a, node)))
        z_g = self.to_zg(node.mean(1))
        q = self.zs_conv(h_init)
        z_s = self.to_zs(torch.cat([q.mean(-1), q.std(-1)], -1))
        if self.training and C.ZS_NOISE > 0:
            z_s = z_s + C.ZS_NOISE * torch.randn_like(z_s)
        return z_g, z_s


# ================================================================ two-speed neural CDE
class TwoSpeedCDE(nn.Module):
    """ODEBrain's gated vector field with adaptive decay, plus a CDE drive by the EEG control path.
    The fast state does not read the slow one, so training the slow state (stage 2) cannot change e(t)."""

    def __init__(self, k=C.K_CTRL):
        super().__init__()
        df, da, hid = C.D_FAST, C.D_SLOW, C.D_HID
        self.k = k
        self.h_f = nn.Sequential(nn.LayerNorm(df), nn.Linear(df, hid), nn.Tanh(), nn.Linear(hid, df))
        self.g_f = nn.Linear(df, df)
        self.F = nn.Sequential(nn.LayerNorm(df), nn.Linear(df, hid), nn.Tanh(), nn.Linear(hid, df * k), nn.Tanh())
        self.lam_f = nn.Sequential(nn.Linear(C.D_ZS, 16), nn.Tanh(), nn.Linear(16, 1), nn.Softplus())
        self.h_a = nn.Sequential(nn.LayerNorm(df + da), nn.Linear(df + da, hid // 2), nn.Tanh(),
                                 nn.Linear(hid // 2, da))
        self.g_a = nn.Linear(df + da, da)
        self.lam_a = nn.Parameter(torch.zeros(1))

    def decay(self, z_s):
        return C.LAMBDA_MIN + self.lam_f(z_s)                     # (B, 1), per second

    def forward(self, zf, za, dxdt, decay):
        drift = (torch.sigmoid(self.g_f(zf)) + 1) * self.h_f(zf) - decay * zf
        drive = torch.einsum("bdk,bk->bd", self.F(zf).view(-1, C.D_FAST, self.k), dxdt) / math.sqrt(self.k)
        zin = torch.cat([zf, za], -1)
        dza = C.EPS_SLOW * ((torch.sigmoid(self.g_a(zin)) + 1) * self.h_a(zin) - F.softplus(self.lam_a) * za)
        return drift + drive, dza


def integrate(func, zf, za, X, decay, method=C.ODE_METHOD):
    """Fixed-step solver over a piecewise-linear control path X (B, n, K) on the 1 / MODEL_FS grid.
    dX/dt is constant inside each step. Returns the states at grid points 1..n-1."""
    dt = 1.0 / C.MODEL_FS
    out_f, out_a = [], []
    for k in range(X.shape[1] - 1):
        u = (X[:, k + 1] - X[:, k]) / dt

        def f(a, b):
            return func(a, b, u, decay)

        if method == "euler":
            d1 = f(zf, za)
            zf, za = zf + dt * d1[0], za + dt * d1[1]
        elif method == "midpoint":
            d1 = f(zf, za)
            d2 = f(zf + dt / 2 * d1[0], za + dt / 2 * d1[1])
            zf, za = zf + dt * d2[0], za + dt * d2[1]
        else:                                                   # classical RK4
            k1 = f(zf, za)
            k2 = f(zf + dt / 2 * k1[0], za + dt / 2 * k1[1])
            k3 = f(zf + dt / 2 * k2[0], za + dt / 2 * k2[1])
            k4 = f(zf + dt * k3[0], za + dt * k3[1])
            zf = zf + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            za = za + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        out_f.append(zf)
        out_a.append(za)
    return torch.stack(out_f, 1), torch.stack(out_a, 1)


# ================================================================ alternative cores (same front-end, init and losses)
class DilatedConvCore(nn.Module):
    """Causal dilated residual conv stack (TCN; the dilated-conv family of the Auditory EEG Challenge). Each block:
    depthwise k=3 conv at dilation d, GELU, pointwise mixing, residual, channel norm. Dilations 1..32 give a
    receptive field of 127 frames (~2 s at 64 Hz). The initial state z0 enters as a bias on the input."""

    DILATIONS = (1, 2, 4, 8, 16, 32)

    def __init__(self, d_in, d):
        super().__init__()
        self.inp = nn.Conv1d(d_in, d, 1)
        self.dw = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k, groups=d) for k in self.DILATIONS)
        self.pw = nn.ModuleList(nn.Conv1d(d, d, 1) for _ in self.DILATIONS)
        self.norms = nn.ModuleList(ChanNorm(d) for _ in self.DILATIONS)
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, x, z0):                                   # (B, d_in, T), (B, d) -> (B, d, T), causal
        h = self.inp(x) + z0[:, :, None]
        for dw, pw, norm, k in zip(self.dw, self.pw, self.norms, self.DILATIONS):
            h = norm(h + self.drop(pw(F.gelu(dw(F.pad(h, (2 * k, 0)))))))
        return h


class S4DLayer(nn.Module):
    """Diagonal state-space layer (S4D, Gu et al. 2022): per channel a linear ODE
        dx/dt = A x + B u,   y = Re(C x) + D u,   A diagonal complex (N modes), B = 1,
    discretised exactly (zero-order hold) with a learned step per channel, i.e. a continuous-time model like the CDE,
    but linear, so it runs as one causal convolution (FFT) instead of a step-by-step solver. Time constants at
    init span 2 / dt steps = 31 ms .. 3.1 s at 64 Hz (S4D-Lin: A = -1/2 + i pi n)."""

    def __init__(self, d, n=16, dt_min=0.01, dt_max=1.0):
        super().__init__()
        self.log_dt = nn.Parameter(torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.log_neg_re = nn.Parameter(torch.full((d, n), math.log(0.5)))
        self.im = nn.Parameter(math.pi * torch.arange(n).float().repeat(d, 1))
        self.c = nn.Parameter(torch.randn(d, n, 2) * 0.5 ** 0.5)
        self.D = nn.Parameter(torch.ones(d))

    def kernel(self, L):
        A = torch.complex(-self.log_neg_re.exp(), self.im)                                      # (d, n)
        dtA = A * self.log_dt.exp()[:, None]
        cz = torch.view_as_complex(self.c) * (torch.exp(dtA) - 1) / A                          # ZOH
        k = torch.arange(L, device=dtA.device)
        return 2 * torch.einsum("dn,dnl->dl", cz, torch.exp(dtA[..., None] * k)).real          # (d, L)

    def forward(self, u):                                       # (B, d, L) -> (B, d, L), causal
        L = u.shape[-1]
        y = torch.fft.irfft(torch.fft.rfft(u, 2 * L) * torch.fft.rfft(self.kernel(L), 2 * L), 2 * L)[..., :L]
        return y + self.D[:, None] * u


class SSMCore(nn.Module):
    """Three S4D layers, each followed by GELU, pointwise mixing, residual and channel norm. z0 enters as an input bias."""

    def __init__(self, d_in, d, n_layers=3, n_modes=16):
        super().__init__()
        self.inp = nn.Conv1d(d_in, d, 1)
        self.ssm = nn.ModuleList(S4DLayer(d, n_modes) for _ in range(n_layers))
        self.pw = nn.ModuleList(nn.Conv1d(d, d, 1) for _ in range(n_layers))
        self.norms = nn.ModuleList(ChanNorm(d) for _ in range(n_layers))
        self.drop = nn.Dropout(C.DROPOUT)

    def forward(self, x, z0):
        h = self.inp(x) + z0[:, :, None]
        for ssm, pw, norm in zip(self.ssm, self.pw, self.norms):
            h = norm(h + self.drop(pw(F.gelu(ssm(h)))))
        return h


class ODEEEGEncoder(nn.Module):
    """core = "cde" (the proposal), "gru" (same front-end and init, discrete recurrence), "none" (conv front-end
    only, no slow state), "dconv" (causal dilated convs) or "ssm" (S4D state-space layers). dconv and ssm run over
    the whole crop (init window included) and keep the GRU's slow state, so they are drop-in replacements."""

    def __init__(self, n_subjects, core=C.CORE):
        super().__init__()
        self.core, self.n_init = core, int(C.INIT_S * C.MODEL_FS)
        raw = core == "cde_raw"                                 # Option A: no channel mixing before the CDE
        self.adapter = SubjectAdapter(n_subjects, C.N_CH) if C.SUBJECT_ADAPTER and not raw else None
        self.front = RawFrontEnd() if raw else ConvFrontEnd()
        self.init = InitState(C.N_CH if raw else C.D_FEAT)
        self.ctrl = ChannelAffine(C.N_CH) if raw else nn.Sequential(nn.Linear(C.D_FEAT, C.K_CTRL),
                                                                   nn.LayerNorm(C.K_CTRL))
        self.to_z0_f = nn.Linear(C.D_ZG + C.D_ZS, C.D_FAST)
        self.to_z0_a = nn.Linear(C.D_ZG + C.D_ZS, C.D_SLOW)
        if core in ("cde", "cde_raw"):
            self.func = TwoSpeedCDE(C.N_CH if raw else C.K_CTRL)
        elif core == "gru":
            self.gru_f = nn.GRU(C.K_CTRL, C.D_FAST, batch_first=True)
            self.gru_a = nn.GRU(C.D_FAST, C.D_SLOW, batch_first=True)
        elif core == "none":
            self.lin_f = nn.Linear(C.D_FEAT, C.D_FAST)
        elif core in ("dconv", "ssm"):
            setattr(self, core, DilatedConvCore(C.K_CTRL, C.D_FAST) if core == "dconv" else SSMCore(C.K_CTRL, C.D_FAST))
            self.gru_a = nn.GRU(C.D_FAST, C.D_SLOW, batch_first=True)
        else:
            raise ValueError(core)
        self.head_e = nn.Sequential(nn.LayerNorm(C.D_FAST), nn.Linear(C.D_FAST, C.EMB_DIM))

    def forward(self, eeg, subj):
        n0 = self.n_init
        x = self.adapter(eeg, subj) if self.adapter is not None else eeg
        h = self.front(x)                                       # (B, D_FEAT, T64)
        z_g, z_s = self.init(eeg[..., :2 * n0], h[..., :n0])    # graph part on un-adapted EEG (mirror-invariant)
        zi = torch.cat([z_g, z_s], -1)
        zf0, za0 = torch.tanh(self.to_z0_f(zi)), torch.tanh(self.to_z0_a(zi))
        X = self.ctrl(h.transpose(1, 2))                        # (B, T64, K)
        if self.core in ("cde", "cde_raw"):
            zf, za = integrate(self.func, zf0, za0, X[:, n0 - 1:], self.func.decay(z_s))
        elif self.core == "gru":
            zf, _ = self.gru_f(X[:, n0:], zf0[None].contiguous())
            za, _ = self.gru_a(zf, za0[None].contiguous())
        elif self.core in ("dconv", "ssm"):
            seq = getattr(self, self.core)(X.transpose(1, 2), zf0)          # (B, D_FAST, T64), causal
            zf = seq[:, :, n0:].transpose(1, 2).contiguous()
            za, _ = self.gru_a(zf, za0[None].contiguous())
        else:
            zf = self.lin_f(h[..., n0:].transpose(1, 2))
            za = zf.new_zeros(*zf.shape[:2], C.D_SLOW)
        return dict(e=self.head_e(zf), zf=zf, slow=za, z_s=z_s)  # zf[:, j] is grid point n0 + j


# ================================================================ speech side, matching, tracker
class SpeechTower(nn.Module):
    """Per-talker speech features at 128 Hz -> EMB_DIM at 64 Hz. Shared by both talkers."""

    def __init__(self, n_feat):
        super().__init__()
        d = C.EMB_DIM
        self.inp = nn.Conv1d(n_feat, d, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, 3, padding=dl, dilation=dl), nn.GELU(), ChanNorm(d), nn.Dropout(0.1))
            for dl in (1, 2, 4))
        self.out = nn.Conv1d(d, d, 1)

    def forward(self, x):                                       # (N, F, T128) -> (N, D, T128 / 2)
        h = self.inp(F.avg_pool1d(x, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


def windowed_pearson(a, b, win, hop):
    """a (B, 1, D, T), b (B, S, D, T) -> (B, S, nW): Pearson over time inside each window, mean over D."""
    B, S, D, T = b.shape
    a = a.expand(B, S, D, T)

    def pool(x):
        return F.avg_pool1d(x.reshape(-1, 1, T), win, hop).view(B, S, D, -1)

    ma, mb = pool(a), pool(b)
    cov = pool(a * b) - ma * mb
    va = (pool(a * a) - ma * ma).clamp_min(1e-6)
    vb = (pool(b * b) - mb * mb).clamp_min(1e-6)
    return (cov / (va * vb).sqrt()).mean(2)


class Matcher(nn.Module):
    """Pearson between e(t) and each talker's embedding at lags 0..0.5 s (EEG lags speech), combined with
    learnable softmax lag weights (a soft, learned latency like SAGE's alignment)."""

    def __init__(self):
        super().__init__()
        self.lags = list(range(0, C.MAX_LAG + 1, C.LAG_STEP))
        self.lag_logits = nn.Parameter(torch.zeros(len(self.lags)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(C.SCALE_INIT)))

    def scale(self):
        return self.log_scale.exp().clamp(1.0, 100.0)

    def forward(self, e, sp, win, hop):
        """e (B, T, D); sp (B, S, D, T + MAX_LAG) -> scores (B, S, nW)."""
        T = e.shape[1]
        ea = e.transpose(1, 2).unsqueeze(1)
        w = torch.softmax(self.lag_logits, 0)
        out = 0
        for wi, lag in zip(w, self.lags):
            out = out + wi * windowed_pearson(ea, sp[..., C.MAX_LAG - lag:C.MAX_LAG - lag + T], win, hop)
        return out


class Tracker(nn.Module):
    """Attention decision every DEC_HOP_S from the matching margin m = score(stream 0) - score(stream 1):
        du/dt = -kappa (u - alpha m),  kappa = slow-state-dependent reaction speed (SGAD's adaptive smoothing,
        in continuous time; solved exactly per step);  g = sigmoid(u / tau),  tau grows with p_switch (SAGE).
    Only m carries stream identity, so swapping the streams flips u and g -> 1 - g."""

    def __init__(self):
        super().__init__()
        n_in = C.D_SLOW + 2
        self.kappa = nn.Linear(n_in, 1)
        self.sw = nn.Sequential(nn.Linear(n_in, 32), nn.GELU(), nn.Linear(32, 1))
        self.alpha = nn.Parameter(torch.tensor(C.MARGIN_SCALE_INIT))
        self.log_tau0 = nn.Parameter(torch.tensor(math.log(C.TAU0)))
        self.tau_gain = nn.Parameter(torch.zeros(1))

    def forward(self, margin, slow):                            # (B, N), (B, N, D_SLOW)
        dm = F.pad((margin[:, 1:] - margin[:, :-1]).abs(), (1, 0))
        feats = torch.cat([slow, margin.abs().unsqueeze(-1), dm.unsqueeze(-1)], -1)
        kappa = C.KAPPA_MIN + (C.KAPPA_MAX - C.KAPPA_MIN) * torch.sigmoid(self.kappa(feats)[..., 0])
        p_sw = torch.sigmoid(self.sw(feats)[..., 0])
        step = 1 - torch.exp(-kappa * C.DEC_HOP_S)
        u, us = margin.new_zeros(margin.shape[0]), []
        for n in range(margin.shape[1]):
            u = u + step[:, n] * (self.alpha * margin[:, n] - u)
            us.append(u)
        u = torch.stack(us, 1)
        tau = self.log_tau0.exp() * (1 + F.softplus(self.tau_gain) * p_sw)
        return dict(g=torch.sigmoid(u / tau), u=u, p_sw=p_sw, kappa=kappa)


class System(nn.Module):
    def __init__(self, n_subjects, n_feat, core=C.CORE):
        super().__init__()
        self.enc = ODEEEGEncoder(n_subjects, core)
        self.tower = SpeechTower(n_feat)
        self.matcher = Matcher()
        self.tracker = Tracker()
        self.forecast = nn.Linear(C.D_FAST, C.N_CH * C.FORECAST_H)

    def speech(self, sp):                                       # (B, S, F, T128) -> (B, S, D, T64)
        B, S, nf, T = sp.shape
        return self.tower(sp.reshape(B * S, nf, T)).view(B, S, C.EMB_DIM, -1)

    def forecast_loss(self, out, eeg):
        """Stage 0 (ODEBrain-style predictive pretraining): from z_f at grid n0 + j predict the next
        FORECAST_H samples of the 64 Hz EEG. Per-item MSE (B,)."""
        H, n0 = C.FORECAST_H, self.enc.n_init
        target = F.avg_pool1d(eeg, 2)[:, :, n0 + 1:].unfold(-1, H, 1).permute(0, 2, 1, 3)  # (B, T_out-H, 62, H)
        zf = out["zf"][:, :target.shape[1]]
        pred = self.forecast(zf).view(*zf.shape[:2], C.N_CH, H)
        return ((pred - target) ** 2).mean(dim=(1, 2, 3))

    def decisions(self, e, sp_emb, slow):
        win, hop = int(C.DEC_WIN_S * C.MODEL_FS), int(C.DEC_HOP_S * C.MODEL_FS)
        sc = self.matcher(e, sp_emb, win, hop)                  # causal: window n ends at idx[n]
        margin = sc[:, 0] - sc[:, 1]
        idx = torch.arange(sc.shape[-1], device=e.device) * hop + win - 1
        return sc, margin, idx, self.tracker(margin, slow[:, idx])


# ================================================================ labels and losses
def window_labels(lab, win, hop):
    """lab (B, T) with -1 = unknown -> majority stream (B, nW) and purity (unknown counts as impure)."""
    p0 = F.avg_pool1d((lab == 0).float()[:, None], win, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], win, hop)[:, 0]
    return (p1 > p0).long(), torch.maximum(p0, p1)


def match_loss(sc_pos, sc_neg, lab, win, hop, scale):
    """InfoNCE per window: positive = attended talker; negatives = unattended talker at the same time
    (teaches attention) + both talkers from another time of the same stimulus (teaches tracking)."""
    wl, pur = window_labels(lab, win, hop)
    valid = pur >= C.MIN_PURITY
    att = sc_pos.gather(1, wl[:, None])[:, 0]
    un = sc_pos.gather(1, (1 - wl)[:, None])[:, 0]
    if not valid.any():
        return sc_pos.sum() * 0, float("nan")
    logits = torch.stack([att, un, sc_neg[:, 0], sc_neg[:, 1]], -1)[valid] * scale
    loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))
    return loss, (att > un)[valid].float().mean().item()


def decision_targets(lab, n_dec):
    """Per decision step: soft target P(stream 0) over the last hop, validity, triangular switch label."""
    win, hop = int(C.DEC_WIN_S * C.MODEL_FS), int(C.DEC_HOP_S * C.MODEL_FS)
    p0 = F.avg_pool1d((lab == 0).float()[:, None], hop, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], hop, hop)[:, 0]
    off = win // hop - 1
    p0, p1 = p0[:, off:off + n_dec], p1[:, off:off + n_dec]
    known = p0 + p1
    target, valid = p0 / known.clamp_min(1e-6), known > 0.5
    sw = ((lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)).float()
    sw = F.pad(sw, (1, 0))
    R = int(C.SWITCH_R_S * C.MODEL_FS)
    kernel = (1 - torch.arange(-R, R + 1, device=lab.device).abs() / R).clamp_min(0).float()
    tri = F.conv1d(sw[:, None], kernel.view(1, 1, -1), padding=R)[:, 0].clamp(max=1)
    idx = torch.arange(n_dec, device=lab.device) * hop + win - 1
    return target, valid, tri[:, idx]


def track_loss(tr, target, valid, sw):
    g = tr["g"].clamp(1e-4, 1 - 1e-4)
    l_g = F.binary_cross_entropy(g[valid], target[valid]) if valid.any() else g.sum() * 0
    l_sw = F.binary_cross_entropy(tr["p_sw"].clamp(1e-4, 1 - 1e-4), sw)
    l_sm = ((1 - C.SMOOTH_BETA * tr["p_sw"][:, 1:]) * (g[:, 1:] - g[:, :-1]).abs()).mean()
    acc = ((g > 0.5) == (target > 0.5))[valid].float().mean().item() if valid.any() else float("nan")
    return l_g + C.LAMBDA_SW * l_sw + C.LAMBDA_SMOOTH * l_sm, dict(gate=l_g.item(), switch=l_sw.item(), gate_acc=acc)
