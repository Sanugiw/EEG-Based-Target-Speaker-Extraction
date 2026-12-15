"""Core checks (CPU/GPU, ~1 min):  python -m src.eeg_diffusion.solospeech.tests.test_core

scheduler (zero terminal SNR, v / x0 / eps identities, DDIM with the exact velocity returns x0), conditioner
alignment and causality, uDiT shapes, gradient flow to every trainable parameter, frozen NODE_V2 equivalence with
NODE_V2's own forward and with the cached features.
"""
import numpy as np
import torch

from ..conditioning import Conditioner
from ..dataset import Data
from ..diffusion import VDiffusion
from ..frozen import ROOT, NodeV2, load_cfg, param_digest
from ..model import Extractor


def test_scheduler():
    d = VDiffusion()
    ab = d.alphas_cumprod
    assert ab[-1].item() == 0.0 and ab[0].item() > 0.99 and (ab[1:] <= ab[:-1]).all()
    x0, eps = torch.randn(4, 50, 8), torch.randn(4, 50, 8)
    t = torch.tensor([0, 10, 500, 999])
    xt, v = d.add_noise(x0, eps, t), d.velocity(x0, eps, t)
    assert torch.allclose(d.pred_x0(xt, v, t), x0, atol=1e-5) and torch.allclose(d.pred_eps(xt, v, t), eps, atol=1e-5)
    ts = d.timesteps(20)
    assert ts[0] == 999 and ts[-1] == 49 and len(ts) == 20
    target = torch.randn(2, 30, 8)

    def oracle_v(x, tt):                                        # exact velocity of the DDIM path towards `target`
        ab_t = d.alphas_cumprod[tt].view(-1, 1, 1)
        e = (x - ab_t.sqrt() * target) / (1 - ab_t).sqrt().clamp_min(1e-8)
        return ab_t.sqrt() * e - (1 - ab_t).sqrt() * target
    for n in (10, 20, 50):
        out = d.sample(oracle_v, target.shape, n, device="cpu")
        assert torch.allclose(out, target, atol=1e-4), n
    print("scheduler ok: ab_T = 0, identities exact, DDIM(10/20/50) with exact v returns x0")


def test_conditioner():
    c = Conditioner("e_ear_haz").eval()
    f = torch.randn(2, 64 + 256, 66)
    y = c(f, 200)
    assert y.shape == (2, 200, 256)
    idx = c.causal_index(320, "cpu")
    assert idx[-1] == 319 and (idx[-200:] >= 64 - 1).all()
    f2 = f.clone()
    f2[:, 200:] += 5                                             # EEG after 200/64 s must not change frames that end earlier
    y2 = c(f2, 200)
    m_last = int(np.floor(200 * 50 / 64)) - 1 - 50              # last window frame ending before EEG frame 200
    assert torch.allclose(y[:, :m_last + 1], y2[:, :m_last + 1], atol=1e-5)
    print("conditioner ok: (2, 320, 66) -> (2, 200, 256), causal")


def test_gradients(cfg):
    stats = {k: dict(mean=torch.zeros(1024), std=torch.ones(1024)) for k in ("mix", "target")}
    m = Extractor(cfg, stats)
    z = torch.randn(2, 1024, 200)
    for p in m.parameters():
        p.grad = None
    m.net.out.weight.data.normal_(0, 1e-3)                       # zero-init output would block grads upstream
    for blk in list(m.net.down) + list(m.net.up):
        blk.ada[-1].weight.data.normal_(0, 1e-3)
    m.net.ada_out[-1].weight.data.normal_(0, 1e-3)
    m.loss(z, z, torch.randn(2, 320, 66)).backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not missing, missing
    print(f"gradients ok: all {sum(1 for _ in m.parameters())} trainable tensors receive gradients")


def test_node_cache(cfg):
    node = NodeV2(ROOT / cfg["paths"]["node_ckpt"])
    d0 = param_digest(node.enc)
    ls = node.store.listens[:3]
    o = node(ls)
    ref = node.enc(*[torch.from_numpy(node.store.full_batch(ls)[k]) for k in ("eeg", "subj")])
    assert torch.allclose(o["e_full"], ref["e_full"], atol=1e-5)
    assert torch.allclose(o["ear"][:, node.enc.n0:], ref["ear"], atol=1e-5)
    assert all(not p.requires_grad for p in node.enc.parameters()) and not node.enc.training
    data = Data(cfg, ROOT / cfg["paths"]["cache"] / "eeg_feats.npy", load_audio=False)
    cached = torch.from_numpy(np.asarray(data.feats[:3], dtype=np.float32))
    assert torch.allclose(cached[..., :64], o["e_full"], atol=2e-2) and param_digest(node.enc) == d0
    print("NODE_V2 ok: frozen, matches its own forward and the cache")


if __name__ == "__main__":
    cfg = load_cfg()
    test_scheduler()
    test_conditioner()
    test_gradients(cfg)
    test_node_cache(cfg)
