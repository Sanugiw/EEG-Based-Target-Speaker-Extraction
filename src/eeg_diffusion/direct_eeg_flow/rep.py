"""Linear train-time overparameterization with structural reparameterization (FastViT, Vasu et al. ICCV 2023;
MobileOne for the conv branches, ExpandNets for the linear ones). Train with the branches; call fuse() for testing,
which returns one plain layer computing exactly the same function (eval-mode BatchNorm statistics).

RepDWConv  causal depthwise conv, kernel k, dilation d. Training branches (all on the left-padded input u):
    sum_j BN_j(DWConv_k^j(u))  +  BN_s(scale * u_now)  +  BN_id(u_now)          u_now = current frame
  -> one DWConv_k with kernel  sum_j g_j W_j  +  (g_s s + g_id) at the last tap,  bias  sum of BN offsets,
     where g = gamma / sqrt(var + eps) and offset = beta - g * mean for each branch.
RepLinear  sum_b W2_b (W1_b x + b1_b) + b2_b  with a wider inner dimension  ->  Linear(W = sum W2_b W1_b,
           b = sum W2_b b1_b + b2_b).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bn_fold(bn):
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return g, bn.bias - g * bn.running_mean


class RepDWConv(nn.Module):
    def __init__(self, ch, kernel, dilation, branches=3):
        super().__init__()
        self.ch, self.k, self.dil = ch, kernel, dilation
        self.pad = (kernel - 1) * dilation
        self.convs = nn.ModuleList(nn.Conv1d(ch, ch, kernel, dilation=dilation, groups=ch, bias=False)
                                   for _ in range(branches))
        self.bns = nn.ModuleList(nn.BatchNorm1d(ch) for _ in range(branches))
        self.scale = nn.Parameter(torch.ones(ch))                   # 1-tap depthwise (1x1) branch
        self.bn_scale = nn.BatchNorm1d(ch)
        self.bn_id = nn.BatchNorm1d(ch)                             # identity branch

    def forward(self, u):
        """u (B, ch, pad + T) left-padded input -> (B, ch, T), causal."""
        now = u[:, :, self.pad:]
        y = sum(bn(conv(u)) for conv, bn in zip(self.convs, self.bns))
        return y + self.bn_scale(now * self.scale[None, :, None]) + self.bn_id(now)

    @torch.no_grad()
    def fuse(self):
        w = torch.zeros(self.ch, 1, self.k, device=self.scale.device)
        b = torch.zeros(self.ch, device=self.scale.device)
        for conv, bn in zip(self.convs, self.bns):
            g, o = _bn_fold(bn)
            w += conv.weight * g[:, None, None]
            b += o
        g, o = _bn_fold(self.bn_scale)
        w[:, 0, -1] += g * self.scale
        b += o
        g, o = _bn_fold(self.bn_id)
        w[:, 0, -1] += g
        b += o
        out = nn.Conv1d(self.ch, self.ch, self.k, dilation=self.dil, groups=self.ch, bias=True).to(w.device)
        out.weight.copy_(w)
        out.bias.copy_(b)
        return out


class RepLinear(nn.Module):
    def __init__(self, d_in, d_out, branches=2, expand=2, out_std=None):
        super().__init__()
        inner = expand * max(d_in, d_out)
        self.d_in, self.d_out = d_in, d_out
        self.w1 = nn.ModuleList(nn.Linear(d_in, inner) for _ in range(branches))
        self.w2 = nn.ModuleList(nn.Linear(inner, d_out) for _ in range(branches))
        for l in self.w2:                                             # each branch starts at the size of one Linear
            nn.init.normal_(l.weight, 0, (out_std if out_std is not None else inner ** -0.5) / branches ** 0.5)
            nn.init.zeros_(l.bias)

    def forward(self, x):
        return sum(l2(l1(x)) for l1, l2 in zip(self.w1, self.w2))

    @torch.no_grad()
    def fuse(self):
        W = sum(l2.weight.float() @ l1.weight.float() for l1, l2 in zip(self.w1, self.w2))
        b = sum(l2.weight.float() @ l1.bias.float() + l2.bias.float() for l1, l2 in zip(self.w1, self.w2))
        out = nn.Linear(self.d_in, self.d_out).to(W.device)
        out.weight.copy_(W)
        out.bias.copy_(b)
        return out


def reparameterize(module):
    """Replace every Rep* submodule by its fused plain layer, in place. Returns the module (eval mode)."""
    module.eval()
    for name, child in list(module.named_children()):
        if isinstance(child, (RepDWConv, RepLinear)):
            setattr(module, name, child.fuse())
        else:
            reparameterize(child)
    return module


@torch.no_grad()
def rep_check():
    torch.manual_seed(0)
    conv = RepDWConv(16, 3, 4)
    lin = RepLinear(16, 8)
    x = torch.randn(4, 16, 50)
    for _ in range(3):                                                # give the BNs non-trivial running stats
        conv.train()(torch.randn(4, 16, 58) * 2 + 1)
    conv.eval()
    for bn in [*conv.bns, conv.bn_scale, conv.bn_id]:
        bn.weight.uniform_(0.5, 1.5); bn.bias.uniform_(-0.5, 0.5)
    u = F.pad(x, (conv.pad, 0))
    e1 = (conv(u) - conv.fuse()(u)).abs().max().item()
    xl = torch.randn(4, 10, 16)
    e2 = (lin(xl) - lin.fuse()(xl)).abs().max().item()
    print(f"RepDWConv fused max err {e1:.2e}, RepLinear fused max err {e2:.2e}")
    assert e1 < 1e-4 and e2 < 1e-4


if __name__ == "__main__":
    rep_check()
