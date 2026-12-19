"""Train-time overparameterization: the folded DirectFlow equals the unfolded one (sequence and streaming paths).

    python -m src.eeg_diffusion.direct_eeg_flow.tests.test_rep
"""
import copy

import torch

from ..model import DirectFlow
from ..train import load_cfg, HERE


@torch.no_grad()
def main():
    torch.manual_seed(0)
    cfg = load_cfg(HERE / "config.yaml")
    cfg["model"]["rep"] = dict(enabled=True, conv_branches=3, lin_branches=2, lin_expand=2)
    m = DirectFlow(cfg)
    m.train()
    for _ in range(3):                                   # non-trivial BatchNorm statistics
        m(torch.randn(4, 1024, 60), torch.rand(4), torch.rand(4), torch.randn(4, 60, 256))
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.weight.uniform_(0.5, 1.5); mod.bias.uniform_(-0.3, 0.3)
    m.eval()
    n_train = sum(p.numel() for p in m.parameters())
    f = copy.deepcopy(m).reparameterize()
    n_test = sum(p.numel() for p in f.parameters())
    x, c, p = torch.randn(2, 1024, 80), torch.randn(2, 80, 256), torch.rand(2, 80)
    v0, _ = m.endpoint(x, c, p)
    v1, _ = f.endpoint(x, c, p)
    e_seq = (v0 - v1).abs().max().item() / v0.abs().max().item()
    st, outs = f.init_state(), []
    for i in range(0, 80, 4):
        o, st = f.forward_chunk(x[..., i:i + 4], c[:, i:i + 4], p[:, i:i + 4], st)
        outs.append(o)
    e_str = (torch.cat(outs, -1) - v0).abs().max().item() / v0.abs().max().item()
    print(f"params train {n_train:,} -> test {n_test:,}; relative max error: folded {e_seq:.1e}, folded+streaming {e_str:.1e}")
    assert e_seq < 1e-4 and e_str < 1e-3


if __name__ == "__main__":
    main()
