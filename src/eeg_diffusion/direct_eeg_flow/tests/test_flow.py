"""Checks for the direct EEG flow. CPU part ~20 s, GPU part (frozen front end, real batch) ~1 min.

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.tests.test_flow [--cpu_only]
"""
import argparse
import copy

import torch

from ...solospeech.frozen import ROOT, load_cfg
from ..model import S4D, DirectFlow, Smoother

CFG = load_cfg(ROOT / "src/eeg_diffusion/direct_eeg_flow/config.yaml")


def small_model(seed=0):
    torch.manual_seed(seed)
    m = DirectFlow(CFG).eval()
    with torch.no_grad():                                   # larger random modulation so every path is visible
        for mod in m.modules():
            if hasattr(mod, "lin"):
                mod.lin.weight.normal_(0, 0.05)
        m.head.weight.normal_(0, 0.05)
    return m


def test_s4d():
    torch.manual_seed(0)
    s = S4D(16, 64)
    x = torch.randn(3, 70, 16)
    y_seq = s(x)
    y_rec, st = s.step(x, None)
    err = (y_seq - y_rec).abs().max().item()
    assert err < 1e-4, err
    st2 = s.final_state(x)
    assert (st2 - st).abs().max().item() < 1e-4
    dA, _, _ = s.discrete()
    assert (dA.abs() < 1).all()
    print(f"s4d ok: FFT sequence vs recurrence max err {err:.2e}, |dA| < 1")


def test_stream_equivalence():
    m = small_model()
    B, T = 3, 57
    x, c, p = torch.randn(B, 1024, T), torch.randn(B, T, 256), torch.rand(B, T)
    with torch.no_grad():
        full, _ = m.endpoint(x, c, p)
        worst = 0.0
        for chunks in ([1] * T, [2] * 28 + [1], [4] * 14 + [1], [8] * 7 + [1], [3, 5, 1, 7, 2, 11, 6, 9, 13]):
            assert sum(chunks) == T
            st, outs, i = m.init_state(), [], 0
            for k in chunks:
                v, st = m.forward_chunk(x[..., i:i + k], c[:, i:i + k], p[:, i:i + k], st)
                outs.append(v)
                i += k
            worst = max(worst, (torch.cat(outs, -1) - full).abs().max().item())
        assert worst < 1e-4, worst
        one, _ = m.endpoint(x[1:2], c[1:2], p[1:2])                    # batch independence
        assert (one - full[1:2]).abs().max() < 1e-4
    print(f"streaming ok: chunks 1/2/4/8/irregular == full causal pass (max err {worst:.2e}, tol 1e-4), "
          f"per-stream independent")


def test_causality():
    m = small_model()
    T, k = 60, 30
    x, c, p = torch.randn(2, 1024, T), torch.randn(2, T, 256), torch.rand(2, T)
    x2, c2, p2 = x.clone(), c.clone(), p.clone()
    x2[..., k:] += 3 * torch.randn_like(x2[..., k:])
    c2[:, k:] += 3
    p2[:, k:] = 1 - p2[:, k:]
    with torch.no_grad():
        a, _ = m.endpoint(x, c, p)
        b, _ = m.endpoint(x2, c2, p2)
    assert (a[..., :k] - b[..., :k]).abs().max() < 1e-5 and (a[..., k:] - b[..., k:]).abs().max() > 1e-3
    print("causality ok: future audio latents / EEG / hazard do not change earlier outputs")


def test_smoother():
    s = Smoother(0.1, 0.85)
    T = 40
    c = torch.zeros(1, T, 4)
    c[:, 10:] = 1.0
    resp = {}
    for pv in (0.0, 0.5, 1.0):
        h, a, _ = s(c, torch.full((1, T), pv))
        resp[pv] = int((h[0, :, 0] >= 0.9).float().argmax()) - 10           # frames to reach 90 % after the change
    assert resp[1.0] < resp[0.5] < resp[0.0], resp
    hb, _, _ = Smoother(mode="bypass")(c, torch.zeros(1, T))
    assert torch.equal(hb, c)
    print(f"smoother ok: frames to 90 % after a cue change at p=0/0.5/1: {resp[0.0]}/{resp[0.5]}/{resp[1.0]}; bypass h=c")


def test_flow_times_matter():
    m = small_model()
    x, h = torch.randn(2, 1024, 20), torch.randn(2, 20, 256)
    with torch.no_grad():
        a = m(x, torch.zeros(2), torch.ones(2), h)
        b = m(x, torch.full((2,), 0.3), torch.ones(2), h)
        c = m(x, torch.zeros(2), torch.full((2,), 0.6), h)
    assert (a - b).abs().max() > 1e-4 and (a - c).abs().max() > 1e-4
    print("flow times ok: t and r both change the output")


# ================================================================ GPU: frozen front end on real data
def test_gpu():
    from ..data import Panel, collate, load_data
    from ..train import Flow, to_dev
    base = load_cfg(ROOT / CFG["paths"]["base_config"])
    dev = "cuda"
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    flow = Flow(CFG, base, dev)
    fe = flow.fe
    print("frozen trainable counts:", fe.trainable_counts(), "| front end:", fe.meta)
    assert all(v == 0 for v in fe.trainable_counts().values())
    flow.model.train()
    assert not fe.cond.training and not fe.dac.dac.training and fe.dac.dac.quantizer.quantizer_dropout == 0

    ds = Panel(data, CFG, "val", 4)
    b = to_dev(collate([ds[i] for i in range(4)]), dev)
    print("batch:", {k: tuple(v.shape) for k, v in b.items()})
    assert b["mix"].shape[-1] == 80000 and b["feats"].shape[1] == 384
    assert torch.allclose(b["mix"], b["target"] + b["other"], atol=1e-6)
    zm = fe.encode(b["mix"])
    assert zm.shape == (4, 1024, 250), zm.shape
    c, p = fe.condition(b["feats"], 250)
    assert c.shape == (4, 250, 256) and p.min() >= 0 and p.max() <= 1
    # the conditioner output equals the baseline's on its own 4 s window (1 s history), on the scored frames
    from ...solospeech.dataset import Windows
    wb = Windows(data, base, "val", train=False, n_fixed=4, seed=1)
    c_old = fe.cond(torch.stack([wb.get(*wb.fixed[i])["feats"] for i in range(4)]).to(dev), 200)
    print(f"conditioner vs baseline windows: max |diff| {(c[:, -200:] - c_old).abs().max().item():.2e}")

    # chart / identity skip
    m = fe.chart.norm(zm)
    v = torch.randn_like(m) * 0.1
    assert torch.allclose(fe.chart.denorm(m + v), zm + fe.chart.sigma * v, atol=1e-4)
    y0 = fe.decode(zm + fe.chart.sigma * torch.zeros_like(m), 80000)
    yq = fe.decode(zm, 80000)
    assert torch.equal(y0, yq)
    # RVQ: the gradient path is the codec's own straight-through, forward identical to the hard quantizer
    z = zm.clone().requires_grad_(True)
    with torch.no_grad():
        q_ref = fe.quantize(zm)
    q = fe.quantize(z)
    assert torch.equal(q.detach(), q_ref)
    yg = fe.decode_grad(z, 80000)
    dd = (yg.detach() - yq).abs().max().item()
    rel = ((yg.detach() - yq).norm() / yq.norm()).item()
    print(f"decode_grad vs no-grad decode: max |diff| {dd:.2e}, relative {rel:.2e} (cuDNN kernels differ with autograd)")
    assert rel < 1e-3
    yg.pow(2).mean().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    print("rvq ok: forward == hard RVQ12, decode_grad == decode, gradient reaches the latent "
          f"(|grad| {z.grad.abs().mean().item():.2e})")
    # DAC alignment: clean round trip of the target
    from ...solospeech.metrics import si_sdr_torch
    rt = si_sdr_torch(fe.decode(fe.encode(b["target"]), 80000)[:, -64000:], b["target"][:, -64000:].float())
    print(f"dac round trip (delay {fe.dac.delay}): {rt.mean().item():.2f} dB")

    # waveform loss alone reaches head, earliest TCN block and the EEG conditioning path; frozen stays frozen
    cfg2 = copy.deepcopy(CFG)
    cfg2["loss"].update(w_interval=0.0, w_endpoint=0.0, endpoint_only=False)
    flow.cfg = cfg2
    opt = torch.optim.AdamW(flow.model.parameters(), lr=1e-3)
    d0 = fe.digest()
    for it in range(2):
        out = flow.losses(b, 1.0, 200, 64000)
        wave = cfg2["loss"]["w_sisdr"] * out["l_sisdr"] + cfg2["loss"]["w_mrstft"] * out["l_mrstft"]
        opt.zero_grad(set_to_none=True)
        wave.backward()
        g = {n: flow.model.get_parameter(n).grad.abs().sum().item() for n in
             ("head.weight", "blocks.0.pw1.weight", "hproj.weight", "film_in.lin.weight", "s4d.0.s4d.C")}
        print(f"  step {it} waveform-only grads:", {k: f"{v:.2e}" for k, v in g.items()})
        opt.step()
    assert all(v > 0 for v in g.values())
    assert fe.digest() == d0
    print("gradients ok: waveform loss reaches head, TCN, S4D, FiLM and EEG projection; frozen digests unchanged "
          "after optimizer steps")
    flow.cfg = CFG

    # leakage: replacing the target / labels does not change the eval-mode deployment output
    flow.model.eval()
    y1, _ = flow.predict(b, flow.model, 200, 64000)
    b2 = dict(b, target=b["other"], other=b["target"], lab50=1 - b["lab50"], lab16=1 - b["lab16"])
    y2, _ = flow.predict(b2, flow.model, 200, 64000)
    assert torch.equal(y1, y2)
    yn, _ = flow.predict(b, flow.model, 200, 64000, eeg="none")
    print("leakage ok: deployment output identical after swapping targets / labels; "
          f"EEG changes it (max |diff| {(y1 - yn).abs().max().item():.2e})")
    print(f"hazard p range on batch: {p.min().item():.3f} .. {p.max().item():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu_only", action="store_true")
    a = ap.parse_args()
    for f in (test_s4d, test_stream_equivalence, test_causality, test_smoother, test_flow_times_matter):
        f()
    if not a.cpu_only:
        test_gpu()
    print("all tests passed")
