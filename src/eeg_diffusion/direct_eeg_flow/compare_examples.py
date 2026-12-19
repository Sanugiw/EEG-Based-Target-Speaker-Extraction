"""Reconstructed vs. target audio for every method on the same windows (WAVs + waveform/spectrogram plots).

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.compare_examples [--split val] [--n_switch 2 --n_stable 2]

Methods: SoloSpeech v1 (DDIM-20, DDIM-1), drift (1 step), direct EEG flow (run main), plus the DAC round trip of the
target (codec reference). Windows: the first switch / stable windows of the fixed 96-window panel (seed 1), 4 s.
Writes results/eeg_diffusion/compare_examples/<split>/<window>/{*.wav, compare.png} and summary.csv.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from ..solospeech.dataset import Windows
from ..solospeech.eval_splits import load_run
from ..solospeech.frozen import ROOT
from ..solospeech.metrics import si_sdr_torch
from ..solospeech.w2v import make_codec
from .data import Ctx, collate, load_data
from .train import Flow, load_configs

SR = 16000


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n_switch", type=int, default=2)
    ap.add_argument("--n_stable", type=int, default=2)
    ap.add_argument("--flow_run", default="main")
    a = ap.parse_args()
    dev = "cuda"
    _, base = load_configs(argparse.Namespace(config=None, endpoint_only=False, no_waveform=False, memory=None))
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    ws = Windows(data, base, a.split, train=False, n_fixed=96, seed=1)
    sw = lambda it: bool((lambda l: (l != l[0]).any())(ws.get(*it)["lab50"].numpy()))
    picks = [it for it in ws.fixed if sw(it)][:a.n_switch] + [it for it in ws.fixed if not sw(it)][:a.n_stable]
    old = [ws.get(*it) for it in picks]
    ob = {k: torch.stack([o[k] for o in old]).to(dev) for k in old[0]}
    outs = {}

    for run, steps, name in (("proposed", 20, "SoloSpeech v1 DDIM-20"), ("proposed", 1, "SoloSpeech v1 DDIM-1"),
                             ("drift_proposed", 1, "Drift (1 step)")):
        model, ck = load_run(run, dev)
        dac = make_codec(ck["cfg"], dev)
        zm = dac.encode(ob["mix"].float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.sample(zm, ob["feats"], steps, generator=torch.Generator(device=dev).manual_seed(0))
        outs[name] = dac.decode(z.float(), data.win)
        if "roundtrip" not in outs:
            outs["DAC round trip of target"] = dac.decode(dac.encode(ob["target"].float()), data.win)
        del model
        torch.cuda.empty_cache()

    ck = torch.load(ROOT / "checkpoints/eeg_diffusion/direct_eeg_flow" / a.flow_run / "best_sisdr.pt",
                    map_location="cpu", weights_only=False)
    flow = Flow(ck["cfg"], base, dev)
    flow.ema.load_state_dict(ck["ema"])
    flow.ema.reparameterize()                       # fold train-time branches (no-op without --rep)
    c = Ctx(data, ck["cfg"])
    fb = {k: v.to(dev) for k, v in collate([c.get(*it) for it in picks]).items()}
    assert torch.allclose(fb["target"][:, -data.win:].float(), ob["target"].float())   # same samples
    outs["Direct EEG flow"], _ = flow.predict(fb, flow.ema.eval(), c.T_valid, data.win)

    order = ["DAC round trip of target", "SoloSpeech v1 DDIM-20", "SoloSpeech v1 DDIM-1", "Drift (1 step)",
             "Direct EEG flow"]
    root = ROOT / "results/eeg_diffusion/compare_examples" / a.split
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (li, s0) in enumerate(picks):
        l = data.listens[li]
        lab = old[i]["lab50"].numpy()
        sw_t = (np.flatnonzero(np.diff(lab)) + 1) / 50
        tag = f"{i + 1}_{'switch' if len(sw_t) else 'stable'}_{l['subject']}_{l['mix_file'].replace('.wav', '')}_" \
              f"{s0 / SR:.1f}s"
        d = root / tag
        d.mkdir(exist_ok=True)
        ref, mix, oth = ob["target"][i].float(), ob["mix"][i].float(), ob["other"][i].float()
        sigs = [("mixture (input)", mix), ("TARGET: attended talker", ref)] + [(k, outs[k][i]) for k in order]
        peak = max(s.abs().max().item() for _, s in sigs)
        for name, s in sigs:
            fn = name.split(":")[0].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
            sf.write(d / f"{fn}.wav", (s.cpu().numpy() / peak * 0.9).astype(np.float32), SR)
        fig, axs = plt.subplots(len(sigs), 2, figsize=(15, 2.0 * len(sigs)), gridspec_kw=dict(width_ratios=[1, 1.3]))
        t = np.arange(data.win) / SR
        for r, (name, s) in enumerate(sigs):
            x = s.cpu().numpy()
            title = name
            if r != 1:
                si, so = si_sdr_torch(s, ref).item(), si_sdr_torch(s, oth).item()
                title += f"  |  SI-SDR to target {si:.1f} dB  ({'correct' if si > so else 'WRONG'} talker)"
                rows.append(dict(window=tag, method=name, si_sdr=round(si, 2), correct=int(si > so)))
            col = "#c0392b" if r == 1 else "#666666" if r == 0 else "#257de0"
            axs[r, 0].plot(t, x, lw=0.3, color=col)
            axs[r, 0].set_ylim(-peak, peak)
            axs[r, 0].set_title(title, loc="left", fontsize=9, fontweight="bold" if r == 1 else None)
            axs[r, 1].specgram(x, NFFT=512, Fs=SR, noverlap=384, cmap="magma", vmin=-120, vmax=-30)
            axs[r, 1].set_ylim(0, 8000)
            axs[r, 1].set_ylabel("Hz", fontsize=7)
            for ax in axs[r]:
                for st in sw_t:
                    ax.axvline(st, color="cyan" if ax is axs[r, 1] else "k", ls="--", lw=1)
        axs[-1, 0].set_xlabel("time (s)")
        axs[-1, 1].set_xlabel("time (s)")
        fig.suptitle(f"{tag.replace('_', ' ')} — dashed = attention switch; left: waveform, right: spectrogram",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(d / "compare.png", dpi=110)
        plt.close(fig)
        print(tag, {r_["method"]: r_["si_sdr"] for r_ in rows if r_["window"] == tag}, flush=True)
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", root)


if __name__ == "__main__":
    main()
