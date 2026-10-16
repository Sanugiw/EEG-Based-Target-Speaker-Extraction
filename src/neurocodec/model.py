"""Switch-aware NeuroCodec.

Reference pipeline (poster / neurocodec.py), kept as-is:

   mixture -> [frozen DAC encoder] -> Z_mix ------------------------------------+
   EEG -> BatchNorm -> Chebyshev GCN (learnable A) -> Conv1D stack -> E ------> [CM-S3 x4] -> Z_tgt
   CM-S3 = (+PE) LN -> multi-head cross-attn (audio = query, EEG = key/value) -> +res
           -> LN -> Mamba (LP / Conv1D / SiLU / selective SSM / gate / LP)     -> +res
   Z_tgt -> [RVQ, 9 codebooks] -> [frozen DAC decoder] -> waveform  (done in model_adapter.py)

What changed for *our* dataset (62 ch @128 Hz, attention switches every ~10 s inside a trial):

 1. Learnable temporal filter bank in front of the GCN - the delta/theta band carries the envelope
    tracking that AAD lives on, and a per-electrode multi-scale depthwise conv learns it rather
    than relying on a single fixed band-pass.
 2. Per-subject FiLM + electrode gain.  18 subjects with different caps/impedances; a shared
    encoder underfits them.  Unseen subjects fall back to the mean embedding.
 3. Frame-wise attended-speaker head on the EEG branch (AUX_STATE_HEAD).  The reference model is
    trained on a *static* target, so nothing in it has to know *when* attention moved.  Ours is
    supervised at 50 Hz with the 179/184 timeline, which is what actually adapts the EEG encoder to
    a switching paradigm, and its posterior is fed back into the EEG features (STATE_FEEDBACK) as
    an explicit "which ear is attended right now" signal. pretrain_eeg.py trains this encoder + head
    alone first; train.py then fine-tunes it inside the full model at a lower learning rate.
 4. Bidirectional selective SSM over the EEG sequence - the attention state is a slowly varying
    latent sequence, and within an offline 4 s window both directions are legitimate evidence.
 5. Band-limited cross-attention (ATTN_WINDOW_S).  Global attention over a window that straddles a
    switch averages contradictory EEG evidence; restricting each audio frame to +/-1 s of EEG keeps
    the conditioning time-local so the output can actually follow the switch.

The selective scan is pure PyTorch (no mamba-ssm / CUDA extension needed): a chunked log-space
parallel scan, numerically identical to the sequential recurrence (~3e-7 rel. error) and ~12x
faster.  If mamba-ssm is installed its CUDA kernel is used instead.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import config as C
except ImportError:                                     # importable without the config module
    C = None

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_scan
except Exception:
    _cuda_scan = None

SCAN_CHUNK = 25           # chunk length of the parallel scan (must be small enough for exp())
DA_CLAMP = -3.0           # per-step log-decay floor; e^-3 = 0.05 already forgets within a few steps
DT_MAX = 1.0              # ceiling on the step size. DA_CLAMP bounds the *decay* but the input
                          # gain dt*B*x grows linearly in dt, so dt needs its own bound; a step of
                          # 1.0 is already far above the dt_max=0.1 the initialisation targets.


# ------------------------------------------------------------------ selective scan
def selective_scan(x, dt, A, Bm, Cm, D=None, chunk=SCAN_CHUNK):
    """h_t = exp(dt_t*A) h_{t-1} + dt_t*B_t*x_t ;  y_t = C_t.h_t + D*x_t

    x  (B,L,E)   dt (B,L,E)   A (E,S)   Bm (B,L,S)   Cm (B,L,S)   D (E,)  ->  y (B,L,E)

    Chunked log-space form: inside a chunk h_t = e^{cum_t} h_{-1} + e^{cum_t} * cumsum(e^{-cum_s} b_s),
    so only L/chunk sequential steps are needed instead of L.
    """
    Bsz, L, E = x.shape
    S = A.shape[-1]
    dA = (dt.unsqueeze(-1) * A).clamp(min=DA_CLAMP)                 # (B,L,E,S) <= 0
    b = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)        # (B,L,E,S)

    pad = (-L) % chunk
    if pad:
        dA = F.pad(dA, (0, 0, 0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
        Cm = F.pad(Cm, (0, 0, 0, pad))
    nc = (L + pad) // chunk
    dA = dA.view(Bsz, nc, chunk, E, S)
    b = b.view(Bsz, nc, chunk, E, S)
    Cc = Cm.view(Bsz, nc, chunk, S)

    h = x.new_zeros(Bsz, E, S)
    ys = []
    for c in range(nc):
        cum = torch.cumsum(dA[:, c], 1)                             # (B,chunk,E,S)
        dec = torch.exp(cum)
        ht = dec * h.unsqueeze(1) + dec * torch.cumsum(b[:, c] * torch.exp(-cum), 1)
        ys.append((ht * Cc[:, c].unsqueeze(2)).sum(-1))             # (B,chunk,E)
        h = ht[:, -1]
    y = torch.cat(ys, 1)[:, :L]
    return y + x * D if D is not None else y


class SelectiveSSM(nn.Module):
    """S6 / Mamba selective state space layer (the 'Selective SSM' box of the poster)."""

    def __init__(self, d_inner, d_state=16, dt_rank=None):
        super().__init__()
        self.d_state = d_state
        self.dt_rank = dt_rank or max(d_inner // 16, 8)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x):                                           # (B,L,E)
        A = -torch.exp(self.A_log.float())
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], -1)
        dt = F.softplus(self.dt_proj(dt)).clamp(max=DT_MAX)
        if _cuda_scan is not None and x.is_cuda:                    # (B,E,L) layout for the kernel
            y = _cuda_scan(x.transpose(1, 2).contiguous(), dt.transpose(1, 2).contiguous(), A,
                           Bm.transpose(1, 2).contiguous(), Cm.transpose(1, 2).contiguous(),
                           self.D.float(), delta_softplus=False)
            return y.transpose(1, 2)
        return selective_scan(x.float(), dt.float(), A, Bm.float(), Cm.float(), self.D.float()).to(x.dtype)


class MambaBlock(nn.Module):
    """LP -> Conv1D -> SiLU -> selective SSM -> gate -> LP  (the poster's Mamba Block)."""

    def __init__(self, d, expand=2, d_state=16, d_conv=4, reverse=False):
        super().__init__()
        di = expand * d
        self.reverse = reverse
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, padding=d_conv - 1, groups=di)
        self.ssm = SelectiveSSM(di, d_state)
        self.out_proj = nn.Linear(di, d)

    def forward(self, x):                                           # (B,L,d)
        if self.reverse:
            x = x.flip(1)
        L = x.shape[1]
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))     # causal conv
        y = self.out_proj(self.ssm(u) * F.silu(z))
        return y.flip(1) if self.reverse else y


class BiMambaBlock(nn.Module):
    """Forward + backward selective SSM. Used on the EEG branch only (offline windows).

    Pre-norm, like CMS3Block. Normalising *after* the branches instead leaves them reading
    unnormalised input and makes the loss blind to their scale: the branch outputs then grow
    ~100x per step (4.8e1 -> 3.8e9 in six steps) until the forward pass overflows to NaN.
    """

    def __init__(self, d, d_state=16):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fwd = MambaBlock(d, d_state=d_state)
        self.bwd = MambaBlock(d, d_state=d_state, reverse=True)

    def forward(self, x):
        h = self.norm(x)
        return x + self.fwd(h) + self.bwd(h)


# ------------------------------------------------------------------ EEG encoder
class ChebGCN(nn.Module):
    """Chebyshev spectral graph conv over electrodes with a learnable adjacency A.

    Same formulation as Chebynet in the reference EEG encoder; A stays a free parameter so the
    learned topology can be read out afterwards (the poster's electrode-importance maps).
    """

    def __init__(self, n_nodes, out_ch, K=3):
        super().__init__()
        self.K = K
        self.A = nn.Parameter(torch.randn(n_nodes, n_nodes) * 0.01 + 0.1)
        self.W = nn.Parameter(torch.randn(K, out_ch, n_nodes) / math.sqrt(n_nodes))
        self.b = nn.Parameter(torch.zeros(out_ch))
        self.act = nn.PReLU(out_ch)

    def laplacian(self):
        A = F.relu(0.5 * (self.A + self.A.t()))
        d = A.sum(1).clamp_min(1e-6).rsqrt()
        return -(d[:, None] * A * d[None, :])                       # scaled Laplacian  (L - I)

    def forward(self, x):                                           # (B,N,T)
        L = self.laplacian()
        Tk = [x, torch.einsum("nm,bmt->bnt", L, x)]
        for _ in range(2, self.K):
            Tk.append(2 * torch.einsum("nm,bmt->bnt", L, Tk[-1]) - Tk[-2])
        out = sum(torch.einsum("cn,bnt->bct", self.W[k], Tk[k]) for k in range(self.K))
        return self.act(out + self.b[None, :, None])


class TemporalFilterBank(nn.Module):
    """Per-electrode multi-scale depthwise convolutions = a learnable band split at 128 Hz.

    Kernels of 9/17/33/65 samples cover roughly 14 / 7.5 / 3.9 / 2 Hz lower edges, i.e. the
    gamma..delta range that cortical speech tracking lives in.
    """

    def __init__(self, n_ch, kernels=(9, 17, 33, 65)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(n_ch, n_ch, k, padding=k // 2, groups=n_ch, bias=False)
                                    for k in kernels])
        self.mix = nn.Conv1d(n_ch * (len(kernels) + 1), n_ch, 1)
        self.norm = nn.BatchNorm1d(n_ch)

    def forward(self, x):                                           # (B,N,T)
        bands = [x] + [c(x)[..., :x.shape[-1]] for c in self.convs]
        return self.norm(self.mix(torch.cat(bands, 1)))


class SwitchAwareEEGEncoder(nn.Module):
    """(B,N,Te) EEG @128 Hz -> (B,Tc,H) features at the codec rate + frame-wise attention logits."""

    def __init__(self, n_ch, hidden, n_subjects=0, dropout=0.1, bimamba=True,
                 d_state=16, state_head=True, state_feedback=True, n_temporal=3):
        super().__init__()
        self.state_head_on, self.state_feedback = state_head, state_feedback and state_head
        self.bn = nn.BatchNorm1d(n_ch)
        self.filters = TemporalFilterBank(n_ch)
        self.gcn = ChebGCN(n_ch, hidden)

        # multi-scale spatial-temporal branches (reference EEGEncoder), receptive field kept short
        # on purpose: ~1 s, so a switch boundary is not smeared across the whole window
        self.branches = nn.ModuleList([nn.Conv1d(hidden, hidden, k, padding=k // 2) for k in (3, 5, 7)])
        self.merge = nn.Conv1d(3 * hidden, hidden, 1)
        self.temporal = nn.ModuleList([nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2 * d, dilation=d), nn.PReLU(hidden), nn.Dropout(dropout))
            for d in (1, 2, 4)[:n_temporal]])

        # per-subject conditioning
        self.n_subjects = n_subjects
        if n_subjects > 0:
            self.subj_emb = nn.Embedding(n_subjects, hidden)
            self.subj_film = nn.Linear(hidden, 2 * hidden)
            self.subj_gain = nn.Parameter(torch.zeros(n_subjects, n_ch))
            nn.init.zeros_(self.subj_film.weight)
            nn.init.zeros_(self.subj_film.bias)

        self.seq = BiMambaBlock(hidden, d_state) if bimamba else nn.Identity()
        self.norm = nn.LayerNorm(hidden)
        if state_head:
            self.state_logits = nn.Linear(hidden, 2)
            self.state_embed = nn.Linear(2, hidden)
            nn.init.zeros_(self.state_embed.weight)
            nn.init.zeros_(self.state_embed.bias)

    def subject_vector(self, subj, B, device):
        if self.n_subjects == 0:
            return None
        if subj is None:                                            # unseen subject -> mean embedding
            return self.subj_emb.weight.mean(0, keepdim=True).expand(B, -1)
        return self.subj_emb(subj)

    def forward(self, eeg, n_frames, subj=None):
        """eeg (B,N,Te); n_frames = codec frames to produce. -> feats (B,Tc,H), logits (B,Tc,2)|None"""
        B = eeg.shape[0]
        sv = self.subject_vector(subj, B, eeg.device)
        x = self.bn(eeg)
        if sv is not None and subj is not None:
            x = x * (1.0 + self.subj_gain[subj].unsqueeze(-1))      # per-subject electrode gain
        x = self.filters(x)
        x = self.gcn(x)
        x = self.merge(torch.cat([b(x) for b in self.branches], 1))
        for blk in self.temporal:
            x = x + blk(x)
        if sv is not None:                                          # FiLM
            g, b = self.subj_film(sv).chunk(2, -1)
            x = x * (1.0 + g.unsqueeze(-1)) + b.unsqueeze(-1)

        # EEG 128 Hz -> codec 50 Hz before the (expensive) sequence model
        x = F.interpolate(x, size=n_frames, mode="linear", align_corners=False).transpose(1, 2)
        x = self.seq(x)
        x = self.norm(x)

        logits = None
        if self.state_head_on:
            logits = self.state_logits(x)
            if self.state_feedback:
                x = x + self.state_embed(torch.softmax(logits, -1))
        return x, logits


# ------------------------------------------------------------------ CM-S3 block
def sinusoidal_pe(L, d, device, dtype=torch.float32):
    pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe.to(dtype)


def band_mask(L, half_width, device):
    """True where attention is *forbidden*: |t_query - t_key| > half_width frames."""
    i = torch.arange(L, device=device)
    return (i[:, None] - i[None, :]).abs() > half_width


class CMS3Block(nn.Module):
    """Cross-Modal Selective State Space block: cross-attention (audio<-EEG) then Mamba."""

    def __init__(self, d, heads=4, d_state=16, dropout=0.1, attn_half_width=None):
        super().__init__()
        self.half_width = attn_half_width
        self.ln_q, self.ln_kv, self.ln_m = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.mamba = MambaBlock(d, d_state=d_state)

    def forward(self, x, e, return_attn=False):                     # x,e: (B,Tc,d)
        L = x.shape[1]
        pe = sinusoidal_pe(L, x.shape[2], x.device, x.dtype)
        q, kv = self.ln_q(x + pe), self.ln_kv(e + pe)
        mask = band_mask(L, self.half_width, x.device) if self.half_width else None
        a, w = self.attn(q, kv, kv, attn_mask=mask, need_weights=return_attn, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.mamba(self.ln_m(x)))
        return (x, w) if return_attn else (x, None)


# ------------------------------------------------------------------ full model
class NeuroCodec(nn.Module):
    """DAC latent in -> DAC latent of the *currently attended* speaker out."""

    def __init__(self, n_eeg_ch=62, latent_dim=1024, hidden=256, n_blocks=4, heads=4,
                 d_state=16, dropout=0.1, n_subjects=0, bimamba=True, state_head=True,
                 state_feedback=True, attn_half_width=None):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, hidden)
        self.eeg_enc = SwitchAwareEEGEncoder(n_eeg_ch, hidden, n_subjects=n_subjects, dropout=dropout,
                                             bimamba=bimamba, d_state=d_state, state_head=state_head,
                                             state_feedback=state_feedback)
        self.blocks = nn.ModuleList([CMS3Block(hidden, heads, d_state, dropout, attn_half_width)
                                     for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)       # at init Z_tgt == Z_mix (identity / "pass the mixture")

    def forward(self, z_mix, eeg, subj=None, return_attn=False):
        """z_mix (B,D,Tc), eeg (B,N,Te) -> dict(z, state_logits, attn)"""
        Tc = z_mix.shape[-1]
        x = self.in_proj(z_mix.transpose(1, 2))
        e, state_logits = self.eeg_enc(eeg, Tc, subj)
        attn = None
        for blk in self.blocks:
            x, w = blk(x, e, return_attn=return_attn)
            if w is not None:
                attn = w
        z = z_mix + self.head(self.out_norm(x)).transpose(1, 2)      # latent correction
        return {"z": z, "state_logits": state_logits, "attn": attn}


def build_eeg_encoder(state_feedback=None):
    return SwitchAwareEEGEncoder(
        C.N_EEG_CHANNELS, C.MODEL_HIDDEN, n_subjects=len(C.SUBJECTS) if C.SUBJECT_FILM else 0,
        dropout=C.DROPOUT, bimamba=C.EEG_BIMAMBA, d_state=C.D_STATE, state_head=C.STATE_HEAD,
        state_feedback=C.STATE_FEEDBACK if state_feedback is None else state_feedback)


def build_model():
    return NeuroCodec(
        n_eeg_ch=C.N_EEG_CHANNELS, latent_dim=C.LATENT_DIM, hidden=C.MODEL_HIDDEN,
        n_blocks=C.MODEL_BLOCKS, heads=C.MODEL_HEADS, d_state=C.D_STATE, dropout=C.DROPOUT,
        n_subjects=len(C.SUBJECTS) if C.SUBJECT_FILM else 0, bimamba=C.EEG_BIMAMBA,
        state_head=C.STATE_HEAD, state_feedback=C.STATE_FEEDBACK,
        attn_half_width=int(C.ATTN_WINDOW_S * C.CODEC_RATE) if C.ATTN_WINDOW_S else None)


def load_weights(module, path, prefix=""):
    """Load the 'model' state dict of a checkpoint (optionally only keys under `prefix`)."""
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    if prefix:
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    res = module.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"[ckpt] {Path(path).name}: missing={res.missing_keys} unexpected={res.unexpected_keys}")
    return ck


def load_model(path=None, device="cpu"):
    """The full NeuroCodec from a train.py checkpoint (default config.CHECKPOINT), in eval mode."""
    path = Path(path or C.CHECKPOINT)
    if not path.exists():
        raise FileNotFoundError(f"{path} - train a model first (python train.py)")
    model = build_model()
    ck = load_weights(model, path)
    print(f"[ckpt] {path.name}: epoch {ck.get('epoch', '?')}, best {C.MONITOR} = {ck.get('best', float('nan')):+.3f}")
    return model.to(device).eval()


if __name__ == "__main__":
    # shape + scan correctness check (no DAC needed):  python model.py
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    B, L, E, S = 2, 97, 48, 8
    x, dt = torch.randn(B, L, E, device=dev), torch.rand(B, L, E, device=dev) * .05 + .001
    A = -torch.rand(E, S, device=dev) * 8 - 1
    Bm, Cm = torch.randn(B, L, S, device=dev), torch.randn(B, L, S, device=dev)
    ref, h = [], x.new_zeros(B, E, S)
    for t in range(L):
        h = torch.exp((dt[:, t].unsqueeze(-1) * A).clamp(min=DA_CLAMP)) * h + \
            dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
        ref.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
    ref = torch.stack(ref, 1)
    got = selective_scan(x, dt, A, Bm, Cm)
    print(f"selective_scan vs sequential recurrence: rel err {(ref - got).abs().max() / ref.abs().max():.2e}")

    m = NeuroCodec(62, n_subjects=18, attn_half_width=50).to(dev)
    out = m(torch.randn(2, 1024, 200, device=dev), torch.randn(2, 62, 512, device=dev),
            torch.tensor([0, 5], device=dev), return_attn=True)
    print("z", tuple(out["z"].shape), "state", tuple(out["state_logits"].shape),
          "attn", tuple(out["attn"].shape))
    print("params(M):", sum(p.numel() for p in m.parameters()) / 1e6,
          "| trainable EEG encoder(M):", sum(p.numel() for p in m.eeg_enc.parameters()) / 1e6)
