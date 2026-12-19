"""Streaming inference, codec receptive-field audit and latency benchmark (batch 1). Run from the project root.

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.stream --run_id main
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.stream --run_id main --chunks 1 2 4 8 --lookahead 8,10 4,4 0,0

Per chunk of k latent frames (k = 2: 40 ms):
  DAC encode     audio buffer [n0 - P_e, n0 + k + L_e) frames -> the k new frames (the frozen encoder is non-causal:
                 L_e future frames are needed for exactness; measured receptive field below)
  conditioner    sliding EEG buffer starting on a multiple of 32 NODE_V2 frames (resampler phase kept), zero padded on
                 the right; only outputs whose inputs are all real are used (the resampler is causal)
  middle block   forward_chunk, explicit state (TCN caches, S4D states, EEG smoother); no replay
  RVQ12+decoder  latent buffer [e0 - P_d, e1 + L_d) -> samples of frames [e0, e1) (+ the 8-sample alignment)
Algorithmic delay = chunk + (L_e + L_d) frames x 20 ms. Streamed output is compared with the full-context offline
output of the same model on the same segment. NODE_V2 features are cached (whole-trial causal run); live NODE_V2 is
not timed here.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..solospeech import metrics as M
from ..solospeech.frozen import ROOT
from .data import load_data
from .train import Flow, load_configs

HOP = 320


@torch.no_grad()
def receptive_fields(fe, device):
    torch.manual_seed(0)
    x = torch.randn(1, 48000, device=device) * 0.1
    z = fe.encode(x)
    c = 24000
    x2 = x.clone(); x2[:, c:] += torch.randn_like(x2[:, c:]) * 0.1
    enc_future = c // HOP - int(((z - fe.encode(x2)).abs().amax(1)[0] > 1e-6).nonzero()[0])
    x3 = x.clone(); x3[:, :c] += torch.randn_like(x3[:, :c]) * 0.1
    enc_past = int(((z - fe.encode(x3)).abs().amax(1)[0] > 1e-6).nonzero()[-1]) - c // HOP
    zq = fe.quantize(z)
    y = fe.dac.dac.decode(zq)[0, 0]
    k = 75
    a = zq.clone(); a[..., k:] += 1
    dec_future = k * HOP - int(((y - fe.dac.dac.decode(a)[0, 0]).abs() > 1e-6).nonzero()[0])
    b = zq.clone(); b[..., :k] += 1
    dec_past = int(((y - fe.dac.dac.decode(b)[0, 0]).abs() > 1e-6).nonzero()[-1]) - k * HOP
    return dict(encoder_future_frames=enc_future, encoder_past_frames=enc_past, decoder_future_samples=dec_future,
                decoder_past_samples=dec_past, alignment_delay_samples=int(fe.dac.delay),
                note="threshold 1e-6 on the frozen DAC; the 8-sample delay is an output alignment, not lookahead")


class Streamer:
    def __init__(self, flow, model, k, L_e, L_d, P_e=10, P_d=12):
        self.f, self.m, self.k, self.L_e, self.L_d, self.P_e, self.P_d = flow, model, k, L_e, L_d, P_e, P_d
        self.sync = torch.cuda.synchronize

    @torch.no_grad()
    def run(self, mix, feats, timing=False):
        """mix (N,) audio of a listen from t = 0, feats (F, 66) NODE_V2 features of the same listen from t = 0."""
        fe, k = self.f.fe, self.k
        T = mix.shape[-1] // HOP
        state, Y, out = self.m.init_state(), [], torch.zeros_like(mix)
        times, emitted = [], 0
        for n0 in range(0, T, k):
            kk = min(k, T - n0)
            t0 = time.perf_counter()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            ev[0].record()
            a0, a1 = max(0, n0 - self.P_e), min(T, n0 + kk + self.L_e)
            z = fe.encode(mix[None, a0 * HOP:a1 * HOP])[..., n0 - a0:n0 - a0 + kk]
            ev[1].record()
            f_end = (n0 + kk) * 64 // 50                              # EEG frames complete by the end of frame n0+kk-1
            g0 = max(0, (f_end - 128) // 32 * 32)
            buf = feats[None, g0:f_end]
            pad = (-buf.shape[1]) % 32 + 32
            buf = F.pad(buf, (0, 0, 0, pad))
            c_all = fe.cond(buf.float(), buf.shape[1] * 25 // 32)
            m0 = g0 * 25 // 32
            c = c_all[:, n0 - m0:n0 - m0 + kk]
            idx = (torch.arange(n0, n0 + kk, device=mix.device) + 1) * 64 // 50 - 1
            p = torch.sigmoid(feats[idx, 65].float())[None]
            ev[2].record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, state = self.m.forward_chunk(fe.chart.norm(z), c, p, state)
            Y.append(z + fe.chart.sigma * v.float())
            ev[3].record()
            have = n0 + kk
            e1 = T if have == T else have - self.L_d                  # frames whose samples are final
            if e1 > emitted:
                d0 = max(0, emitted - self.P_d)
                Yb = torch.cat(Y, -1)[..., d0:have]
                q = fe.quantize(Yb)
                ev[4].record()
                raw = fe.dac.dac.decode(q)[0, 0]
                s0, s1 = emitted * HOP, e1 * HOP                      # global output samples; raw global = g - delay
                r0, r1 = s0 - fe.dac.delay - d0 * HOP, s1 - fe.dac.delay - d0 * HOP
                seg = raw[max(0, r0):r1]
                out[s1 - seg.shape[0]:s1] = seg
                emitted = e1
            else:
                ev[4].record()
            ev[5].record()
            if timing:
                self.sync()
                g = [ev[i].elapsed_time(ev[i + 1]) for i in range(5)]
                times.append(dict(wall_ms=(time.perf_counter() - t0) * 1000, encode=g[0], condition=g[1],
                                  generator=g[2], rvq=g[3], decode=g[4]))
        return out, times


@torch.no_grad()
def offline(flow, model, mix, feats):
    fe = flow.fe
    zm = fe.encode(mix[None])
    c, p = fe.condition(feats[None], zm.shape[-1])          # feats must end where mix ends (condition crops [-T:])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v, _ = model.endpoint(fe.chart.norm(zm), c, p)
    return fe.decode(zm + fe.chart.sigma * v.float(), mix.shape[-1])[0]


def pct(xs, q):
    return float(np.percentile(xs, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="main")
    ap.add_argument("--ckpt", default="best_sisdr.pt")
    ap.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--lookahead", nargs="+", default=["8,10", "4,4", "2,2", "0,0"], help="L_e,L_d frames")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--listens", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ck_path = ROOT / "checkpoints/eeg_diffusion/direct_eeg_flow" / a.run_id / a.ckpt
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    _, base = load_configs(argparse.Namespace(config=None, endpoint_only=False, no_waveform=False, memory=None))
    flow = Flow(ck["cfg"], base, a.device)
    flow.ema.load_state_dict(ck["ema"])
    flow.ema.reparameterize()                       # fold train-time branches (no-op without --rep)
    model = flow.ema.eval()
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    res = dict(ckpt=str(ck_path.relative_to(ROOT)), gpu=torch.cuda.get_device_name(0), precision="bf16 autocast "
               "(middle block), fp32 codec", params=sum(p.numel() for p in model.parameters()), nfe=1,
               receptive_fields=receptive_fields(flow.fe, a.device), equivalence=[], timing={})
    print(json.dumps(res["receptive_fields"]), flush=True)
    n = int(a.seconds * data.sr)
    listens = data.split("val")[:a.listens]
    for l in listens:
        x = torch.from_numpy(data.audio[l["mix_file"]][:, :n]).to(a.device).float()
        mix = x[0] + x[1]
        feats = torch.from_numpy(np.asarray(data.feats[l["idx"]], dtype=np.float32)).to(a.device)
        lab = data.label16(l, 0, n)
        att = torch.from_numpy(np.where(lab == 0, data.audio[l["mix_file"]][0, :n], data.audio[l["mix_file"]][1, :n])).to(a.device).float()
        ref_off = offline(flow, model, mix, feats[:n * 64 // data.sr])
        sc = slice(2 * data.sr, n - data.sr)                       # skip warm-up and the segment's own right edge
        for la in a.lookahead:
            L_e, L_d = map(int, la.split(","))
            for k in a.chunks:
                y, _ = Streamer(flow, model, k, L_e, L_d).run(mix, feats)
                r = dict(listen=l["idx"], chunk=k, L_e=L_e, L_d=L_d,
                         algorithmic_delay_ms=(k + L_e + L_d) * 20,
                         stream_vs_offline_sisdr=M.si_sdr_torch(y[sc], ref_off[sc]).item(),
                         max_abs_err=(y[sc] - ref_off[sc]).abs().max().item(),
                         stream_to_attended=M.si_sdr_torch(y[sc], att[sc]).item(),
                         offline_to_attended=M.si_sdr_torch(ref_off[sc], att[sc]).item())
                res["equivalence"].append(r)
                print(json.dumps(r), flush=True)
    # latency: batch 1, warmed, >= 100 chunks per setting
    l = listens[0]
    x = torch.from_numpy(data.audio[l["mix_file"]][:, :20 * data.sr]).to(a.device).float()
    mix, feats = x[0] + x[1], torch.from_numpy(np.asarray(data.feats[l["idx"]], dtype=np.float32)).to(a.device)
    torch.cuda.reset_peak_memory_stats()
    for la in a.lookahead[:1] + a.lookahead[-1:]:
        L_e, L_d = map(int, la.split(","))
        for k in (2,) + tuple(c for c in a.chunks if c != 2):
            s = Streamer(flow, model, k, L_e, L_d)
            s.run(mix[:2 * data.sr], feats)                          # warm-up
            _, t = s.run(mix, feats, timing=True)
            t = t[5:]
            comp = [sum(r[c] for c in ("encode", "condition", "generator", "rvq", "decode")) for r in t]
            res["timing"][f"chunk{k}_L{L_e},{L_d}"] = dict(
                chunks=len(t), chunk_ms=k * 20, p50_compute_ms=pct(comp, 50), p95_compute_ms=pct(comp, 95),
                p50_wall_ms=pct([r["wall_ms"] for r in t], 50), p95_wall_ms=pct([r["wall_ms"] for r in t], 95),
                rtf_p50=pct(comp, 50) / (k * 20), fits_chunk_p95=pct(comp, 95) < k * 20,
                parts_p50_ms={c: pct([r[c] for r in t], 50) for c in ("encode", "condition", "generator", "rvq", "decode")},
                first_valid_output_ms=(k + L_e + L_d) * 20 + float(np.mean(comp[:1])),
                algorithmic_delay_ms=(k + L_e + L_d) * 20)
            print(f"chunk {k} L {L_e},{L_d}:", json.dumps(res["timing"][f"chunk{k}_L{L_e},{L_d}"]), flush=True)
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    # one-shot 4 s window (comparison with the legacy DDIM-20 4 s timing on this GPU)
    w = mix[None, :4 * data.sr]
    f4 = feats[None, :4 * 64 + 64]
    ts = []
    for i in range(30):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        zm = flow.fe.encode(w)
        c, p = flow.fe.condition(f4, zm.shape[-1])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, _ = model.endpoint(flow.fe.chart.norm(zm), c, p)
        flow.fe.decode(zm + flow.fe.chart.sigma * v.float(), w.shape[-1])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    res["window4s_total_ms_p50"] = pct(ts[5:], 50)
    legacy = ROOT / "results/eeg_diffusion/solospeech/eval_splits/latency.json"
    if legacy.exists():
        res["legacy_ddim20_4s"] = json.loads(legacy.read_text()).get("steps_20")
    out = ROOT / ck["cfg"]["paths"]["results"] / a.run_id / "stream.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("4 s window one-shot p50", res["window4s_total_ms_p50"], "ms ->", out)


if __name__ == "__main__":
    main()
