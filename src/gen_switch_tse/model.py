"""The full system (spec Figure 1) and the per-stage losses (section 8).

    mixture x ──► separator ──► s1, s2 ──► frozen SSL ──► F1, F2 ─┬─► (LayerMix_eeg) ─► cross-attn ◄── EEG branch
          │                                                       │                        │  (NODE_V2 encoder,
          └──────────────────────────► frozen SSL ──► F_mix       │          switch head, soft gate g(t)  latency align)
                                                     │            └─► (LayerMix_gen) ─► C = g F1 + (1 - g) F2
                                                     └──────────────────────────────────► semantic gen (q) ─► acoustic
                                                                                          gen (flow) ─► DAC decoder

Trainable parts (saved per stage, so checkpoints stay small):
    sep  ConvTasNet                      stage 0 (PIT), optionally stage 3
    gen  LayerMix_gen, SemanticGen, AcousticGen        stage 1, frozen in stage 2, low LR in stage 3
    eeg  EEGBranch (NODE_V2 encoder, alignment, cross-attention, head, gate) + LayerMix_eeg   stage 2, stage 3
Frozen, never saved: SSL encoder, k-means tokenizer, DAC codec + latent standardisation.

    python model.py      # self-test on random weights (tiny SSL, fake codec): shapes, stream-swap antisymmetry of
                         # alpha, gradients reach the gate through the frozen generators, frozen parts stay frozen
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from frontend import ConvTasNet, FrozenDAC, FrozenSSL, LatentNorm, LayerMix, Tokenizer, pit_si_sdr, si_sdr
from gate import EEGBranch, gate_losses, mc_uncertainty
from generator import AcousticGen, SemanticGen

PARTS = {"sep": ("sep.",), "gen": ("mix_gen.", "sem.", "ac."), "eeg": ("gate.", "mix_eeg.")}
STAGE_PARTS = {0: ("sep",), 1: ("gen",), 2: ("eeg",), 3: ("eeg", "gen")}


class Frozen:
    """The frozen models (plain object: not part of any state_dict)."""

    def __init__(self, device, random_ssl=False, codec=None, centroids=None, stats=None):
        self.ssl = FrozenSSL(device=device, random_init=random_ssl)
        self.tok = Tokenizer(centroids).to(device)
        self.dac = codec if codec is not None else FrozenDAC(device)
        self.norm = LatentNorm(stats).to(device)

    def latents(self, wav):                                     # (B, N) -> standardised (B, N / 320, LATENT_DIM)
        return self.norm(self.dac.encode(wav))


class System(nn.Module):
    def __init__(self, load_node=True):
        super().__init__()
        self.sep = ConvTasNet()
        self.mix_gen = LayerMix()
        self.sem = SemanticGen()
        self.ac = AcousticGen()
        self.gate = EEGBranch(load_node)
        self.mix_eeg = LayerMix()

    def part_state(self, parts):
        pre = tuple(p for part in parts for p in PARTS[part])
        return {k: v for k, v in self.state_dict().items() if k.startswith(pre)}

    def set_trainable(self, parts):
        pre = tuple(p for part in parts for p in PARTS[part])
        for n, p in self.named_parameters():
            p.requires_grad = n.startswith(pre)
        return [p for p in self.parameters() if p.requires_grad]


def restore(system, upto_stage, ckpt_dir=C.CKPT_DIR, verbose=True):
    """Load, for every part, the best checkpoint of the latest stage <= upto_stage that trained it."""
    for part in PARTS:
        for s in sorted(STAGE_PARTS, reverse=True):
            path = ckpt_dir / f"stage{s}_best.pt"
            if s <= upto_stage and part in STAGE_PARTS[s] + (("sep",) if s == 3 else ()) and path.exists():
                sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
                sd = {k: v for k, v in sd.items() if k.startswith(PARTS[part])}
                if sd:
                    system.load_state_dict(sd, strict=False)
                    if verbose:
                        print(f"[ckpt] {part:3s} <- {path.name}")
                    break


def take(x, w0, W):
    """x (B, T, ...) -> (B, W, ...) frames w0[b] .. w0[b] + W."""
    idx = w0[:, None] + torch.arange(W, device=x.device)[None]
    return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]


def separate(system, mix):
    """Separator in fp32 (outside any autocast): the slot assignment and the SSL input need full precision."""
    with torch.autocast("cuda", enabled=False):
        return system.sep(mix.float())


def assign(s, a, b):
    """True where separator output 0 matches b (i.e. the slots are swapped relative to (a, b))."""
    return si_sdr(s[:, 0], a) + si_sdr(s[:, 1], b) < si_sdr(s[:, 0], b) + si_sdr(s[:, 1], a)


# ================================================================ Stage 0
def stage0_loss(system, fz, b):
    loss, _ = pit_si_sdr(system.sep(b["mix"]), b["a"], b["b"])
    return loss, dict(si_sdr=-loss.item())


# ================================================================ Stage 1: generators with oracle conditioning
def stage1_loss(system, fz, b, augment=True):
    mix, a, bb, tgt, g = b["mix"], b["a"], b["b"], b["tgt"], b["g"]
    B = mix.shape[0]
    with torch.no_grad():
        s = separate(system, mix)
        sw = assign(s, a, bb)[:, None]
        use_sep = (torch.rand(B, 1, device=mix.device) < C.COND_SEP_P)
        cA = torch.where(use_sep, torch.where(sw, s[:, 1], s[:, 0]), a)
        cB = torch.where(use_sep, torch.where(sw, s[:, 0], s[:, 1]), bb)
        hs = fz.ssl(torch.cat([mix, cA, cB, tgt]))
        q = fz.tok(hs[:, 3 * B:])
        x1 = fz.latents(tgt)
    fm, fa, fb = (system.mix_gen(hs[:, i * B:(i + 1) * B]) for i in range(3))
    cond = g[..., None] * fa + (1 - g[..., None]) * fb
    l_sem, acc = system.sem.loss(cond, fm, q, augment)
    l_flow = system.ac.loss(x1, q, cond, fm, augment)
    return l_sem + l_flow, dict(sem=l_sem.item(), flow=l_flow.item(), tok_acc=acc)


# ================================================================ Stages 2-3: EEG branch through the frozen generators
def stage2_loss(system, fz, b, gamma, tune_sep=False):
    mix, left, right, lab = b["mix"], b["left"], b["right"], b["lab"]
    B, W = mix.shape[0], int(C.GEN_WIN_S * C.FS)
    with torch.set_grad_enabled(tune_sep and torch.is_grad_enabled()):
        s = separate(system, mix)
    with torch.autocast("cuda", enabled=False):
        slot0_right = assign(s.detach(), left, right)                       # output 0 holds the right talker
    known = lab >= 0
    y = ((lab == 1) == slot0_right[:, None]).float()                    # 1 = candidate 1 (output 0) attended
    hs = fz.ssl(torch.cat([mix, s[:, 0], s[:, 1]]), grad=tune_sep)
    hm, h1, h2 = hs[:, :B], hs[:, B:2 * B], hs[:, 2 * B:]
    f1e, f2e = system.mix_eeg(h1), system.mix_eeg(h2)
    out = system.gate(b["eeg"], b["subj"], f1e, f2e)
    u, _ = mc_uncertainty(system.gate, b["eeg"], b["subj"], f1e.detach(), f2e.detach())
    losses, acc = gate_losses(out, y, known, lab, u)

    w0 = b["w0"]
    g = take(out["g"], w0, W)[..., None]
    cond = g * take(system.mix_gen(h1), w0, W) + (1 - g) * take(system.mix_gen(h2), w0, W)
    fm = take(system.mix_gen(hm), w0, W)
    tgt = take(b["tgt"].view(B, -1, C.HOP), w0, W).reshape(B, -1)
    with torch.no_grad():
        q = fz.tok(fz.ssl(tgt))
        x1 = fz.latents(tgt)
    losses["sem"], _ = system.sem.loss(cond, fm, q, augment=False)
    losses["flow"] = system.ac.loss(x1, q, cond, fm, augment=False)
    loss = sum(gamma[k] * v for k, v in losses.items())
    if tune_sep:
        with torch.autocast("cuda", enabled=False):
            l_sep, _ = pit_si_sdr(s, left, right)
        loss = loss + 0.1 * l_sep
    logs = {k: v.item() for k, v in losses.items()}
    logs.update(gate_acc=acc, u=u.mean().item())
    return loss, logs


# ================================================================ self-test
class _FakeCodec(nn.Module):
    """Stand-in for DAC in the self-test: a fixed random strided conv."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, C.LATENT_DIM, C.HOP, stride=C.HOP)

    @torch.no_grad()
    def encode(self, wav):
        return self.conv(wav[:, None])


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C.SSL_DIM = 64                                              # tiny random SSL in the self-test
    C.N_CLUSTERS = 50
    import generator
    generator.BOS, generator.MASK = C.N_CLUSTERS, C.N_CLUSTERS + 1
    fz = Frozen(device, random_ssl=True, codec=_FakeCodec().to(device), centroids=np.random.randn(50, 64),
                stats=(np.zeros(C.LATENT_DIM), np.ones(C.LATENT_DIM)))
    system = System().to(device)
    n = {k: sum(p.numel() for n_, p in system.named_parameters() if n_.startswith(v)) for k, v in PARTS.items()}
    print("parameters: " + ", ".join(f"{k} {v / 1e6:.1f} M" for k, v in n.items()))

    B, crop = 2, 6.0
    n_eeg = int(crop * C.EEG_FS)
    N = n_eeg * C.SR // C.EEG_FS
    T = N // C.HOP
    pre, post = int((C.EEG_WARMUP_S + C.ALIGN_D_S) * C.EEG_FS), int(C.ALIGN_D_S * C.EEG_FS)
    lab = torch.zeros(B, T, dtype=torch.long, device=device)
    lab[:, T // 2:] = 1
    batch = dict(eeg=torch.randn(B, C.N_CH, pre + n_eeg + post, device=device), subj=torch.tensor([0, 5], device=device),
                 mix=torch.randn(B, N, device=device) * 0.1, left=torch.randn(B, N, device=device) * 0.05,
                 right=torch.randn(B, N, device=device) * 0.05, tgt=torch.randn(B, N, device=device) * 0.05,
                 lab=lab, w0=torch.tensor([0, T - 200], device=device))

    # stage 2: only the EEG branch trains, gradients arrive through the frozen generators
    system.train()
    system.set_trainable(STAGE_PARTS[2])
    loss, logs = stage2_loss(system, fz, batch, C.GAMMA)
    loss.backward()
    g_gate = sum(p.grad.abs().sum().item() for p in system.gate.parameters() if p.grad is not None)
    g_gen = sum(p.grad.abs().sum().item() for p in system.sem.parameters() if p.grad is not None)
    print("stage 2: " + " ".join(f"{k} {v:.3f}" for k, v in logs.items()) + f" | grad gate {g_gate:.2e}, gen {g_gen}")
    assert g_gate > 0 and g_gen == 0
    system.zero_grad()                                          # gradient of the generation losses alone
    gam = {k: (1.0 if k in ("sem", "flow") else 0.0) for k in C.GAMMA}
    loss, _ = stage2_loss(system, fz, batch, gam)
    loss.backward()
    g_head = sum(p.grad.abs().sum().item() for p in system.gate.head.parameters() if p.grad is not None)
    print(f"  L_sem + L_flow alone -> switch-head gradient {g_head:.2e}")
    assert g_head > 0

    # stream swap: alpha must flip sign (the gate is defined by content, not by separator slot)
    system.eval()
    with torch.no_grad():
        f1, f2 = torch.randn(B, T, C.SSL_DIM, device=device), torch.randn(B, T, C.SSL_DIM, device=device)
        o12 = system.gate(batch["eeg"], batch["subj"], f1, f2)
        o21 = system.gate(batch["eeg"], batch["subj"], f2, f1)
        d_a = (o12["alpha"] + o21["alpha"]).abs().max().item()
        d_p = (o12["p_sw"] - o21["p_sw"]).abs().max().item()
        u, _ = mc_uncertainty(system.gate, batch["eeg"], batch["subj"], f1, f2)
    print(f"stream swap: max |alpha12 + alpha21| {d_a:.1e}, max |p_sw12 - p_sw21| {d_p:.1e}; "
          f"MC-dropout u in [{u.min().item():.1e}, {u.max().item():.1e}]")
    assert d_a < 1e-4 and d_p < 1e-5 and u.max() > 0

    # stage 1 and 0 losses, sampling
    system.train()
    system.set_trainable(STAGE_PARTS[1])
    g = torch.ones(B, 200, device=device)
    b1 = dict(mix=batch["mix"][:, :64000], a=batch["left"][:, :64000], b=batch["right"][:, :64000],
              tgt=batch["tgt"][:, :64000], g=g)
    loss, logs = stage1_loss(system, fz, b1)
    loss.backward()
    print("stage 1: " + " ".join(f"{k} {v:.3f}" for k, v in logs.items()))
    loss, logs = stage0_loss(system, fz, b1)
    print(f"stage 0: si_sdr {logs['si_sdr']:.2f}")
    system.eval()
    with torch.no_grad():
        cond, fm = torch.randn(1, 20, C.SSL_DIM, device=device), torch.randn(1, 20, C.SSL_DIM, device=device)
        q = system.sem.sample(cond, fm)
        x = system.ac.sample(q, cond, fm, steps=2)
    print(f"sampling: tokens {tuple(q.shape)} in [0, {C.N_CLUSTERS}), latents {tuple(x.shape)}")
    assert q.max() < C.N_CLUSTERS and x.shape == (1, 20, C.LATENT_DIM)
    print("self-test passed")
