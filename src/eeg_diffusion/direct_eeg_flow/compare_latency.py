"""Latency of the three generators with one procedure, one after another (batch 1, one 4 s output window).

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.compare_latency

  SoloSpeech v1 (DDIM-20 and DDIM-1), drift (1 step), direct EEG flow (1 evaluation; it also encodes its 1 s of
  real past context, as deployed). Stages timed with CUDA synchronisation: DAC encode, conditioner + generator,
  RVQ + DAC decode. 10 warm-up runs, 50 timed runs, median and p95. NODE_V2 features are cached for all models.
Writes results/eeg_diffusion/direct_eeg_flow/latency_compare.json.
"""
import argparse
import json
import time

import numpy as np
import torch

from ..solospeech.dataset import Windows
from ..solospeech.eval_splits import load_run
from ..solospeech.frozen import ROOT
from ..solospeech.w2v import make_codec
from .data import Panel, collate, load_data
from .train import Flow, load_configs


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def timed(fn, warm=10, reps=50):
    for _ in range(warm):
        fn()
    rows = [fn() for _ in range(reps)]
    keys = rows[0].keys()
    return {k: dict(p50=float(np.median([r[k] for r in rows])), p95=float(np.percentile([r[k] for r in rows], 95)))
            for k in keys}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="main")
    a = ap.parse_args()
    dev = "cuda"
    _, base = load_configs(argparse.Namespace(config=None, endpoint_only=False, no_waveform=False, memory=None))
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    li, s0 = Windows(data, base, "val", train=False, n_fixed=8, seed=1).fixed[0]
    old = Windows(data, base, "val", train=False, n_fixed=8, seed=1).get(li, s0)
    ob = {k: v[None].to(dev) for k, v in old.items()}
    res = dict(gpu=torch.cuda.get_device_name(0), window_s=4.0, batch=1, warmup=10, reps=50, models={})

    for run, steps, name in (("proposed", 20, "SoloSpeech v1, DDIM-20"), ("proposed", 1, "SoloSpeech v1, DDIM-1"),
                             ("drift_proposed", 1, "drift, 1 step")):
        model, ck = load_run(run, dev)
        dac = make_codec(ck["cfg"], dev)

        def fn():
            t0 = sync()
            zm = dac.encode(ob["mix"].float())
            t1 = sync()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.sample(zm, ob["feats"], steps)
            t2 = sync()
            dac.decode(z.float(), data.win)
            t3 = sync()
            return dict(encode=(t1 - t0) * 1e3, generator=(t2 - t1) * 1e3, decode=(t3 - t2) * 1e3, total=(t3 - t0) * 1e3)
        res["models"][name] = dict(nfe=steps, params=sum(p.numel() for p in model.parameters()), **timed(fn))
        print(name, {k: round(v["p50"], 1) for k, v in res["models"][name].items() if isinstance(v, dict)}, flush=True)
        del model
        torch.cuda.empty_cache()

    ck = torch.load(ROOT / "checkpoints/eeg_diffusion/direct_eeg_flow" / a.run_id / "best_sisdr.pt", map_location="cpu",
                    weights_only=False)
    flow = Flow(ck["cfg"], base, dev)
    flow.ema.load_state_dict(ck["ema"])
    flow.ema.reparameterize()                       # fold train-time branches (no-op without --rep)
    m = flow.ema.eval()
    pb = {k: v.to(dev) for k, v in collate([Panel(data, ck["cfg"], "val", 8).c.get(li, s0)]).items()}

    def fn():
        t0 = sync()
        zm = flow.fe.encode(pb["mix"])
        t1 = sync()
        c, p = flow.fe.condition(pb["feats"], zm.shape[-1])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, _ = m.endpoint(flow.fe.chart.norm(zm), c, p)
        t2 = sync()
        flow.fe.decode(zm + flow.fe.chart.sigma * v.float(), pb["mix"].shape[-1])[:, -data.win:]
        t3 = sync()
        return dict(encode=(t1 - t0) * 1e3, generator=(t2 - t1) * 1e3, decode=(t3 - t2) * 1e3, total=(t3 - t0) * 1e3)
    res["models"]["direct EEG flow (4 s + 1 s context)"] = dict(nfe=1, params=sum(p.numel() for p in m.parameters()),
                                                                **timed(fn))
    print("direct", {k: round(v["p50"], 1) for k, v in res["models"]["direct EEG flow (4 s + 1 s context)"].items()
                     if isinstance(v, dict)}, flush=True)
    s = json.loads((ROOT / "results/eeg_diffusion/direct_eeg_flow" / a.run_id / "stream.json").read_text())
    res["direct_flow_streaming_40ms_chunks"] = s["timing"].get("chunk2_L8,10")
    res["algorithmic_delay"] = {"SoloSpeech v1 / drift": "4 s window (whole-window attention) + compute",
                                "direct EEG flow": "chunk 40 ms + codec lookahead 0-360 ms + compute"}
    out = ROOT / "results/eeg_diffusion/direct_eeg_flow/latency_compare.json"
    out.write_text(json.dumps(res, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
