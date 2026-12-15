"""Figures + numbers for encoders.tex: DAC round-trip SI-SDR (continuous / quantised) and a 6 s zoom of both latents.
    cd src/eeg_diffusion; ../../.venv/bin/python docs/make_figs.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "NODE_V2"))
from data import audio_path, load_stereo
import dac

def si_sdr(est, ref):
    a = (est @ ref) / (ref @ ref); t = a * ref; n = est - t
    return 10 * np.log10((t @ t) / (n @ n))

def aligned(y, x, span=64):
    """SI-SDR after removing the decoder's group delay (best shift within +/- span samples), and that shift."""
    m = min(len(x), len(y)) - span
    return max((si_sdr(y[max(s, 0):max(s, 0) + m], x[max(-s, 0):max(-s, 0) + m]), s) for s in range(-span, span + 1))

m = dac.DAC.load(dac.utils.download(model_type="16khz")).eval()
st = load_stereo(audio_path("mix_005.wav"))[:, :16000 * 10]          # first 10 s
res = {}
with torch.no_grad():
    for name, w in (("left", st[0]), ("right", st[1]), ("mixture", st[0] + st[1])):
        x = torch.from_numpy(w)[None, None]
        z = m.encoder(m.preprocess(x, 16000))
        for nq in ("cont", 9, 12):
            zz = z if nq == "cont" else m.quantizer(z, nq)[0]
            y = m.decode(zz)[0, 0].numpy()
            v, shift = aligned(y, w)
            res[f"{name}_{nq}"] = round(float(v), 2); res["delay"] = int(shift)
print(res)
json.dump(res, open(Path(__file__).parent / "dac_roundtrip.json", "w"), indent=1)

d = np.load(ROOT / "cache/eeg_diffusion/latents_S1_trial7_convside_s0_fs.npz")
z, e, lab = d["z_mix"].astype(np.float32), d["e"].astype(np.float32), d["labels"]
full = load_stereo(audio_path("mix_005.wav"))
t0, t1 = 20.0, 26.0
zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
tw = np.arange(int(t0 * 16000), int(t1 * 16000))
ax[0].plot(tw / 16000, full[0, tw], lw=0.4, color="tab:blue", label="left talker")
ax[0].plot(tw / 16000, full[1, tw], lw=0.4, color="tab:red", alpha=0.8, label="right talker")
ax[0].legend(fontsize=8, loc="upper right"); ax[0].set_title("6 s of S1 trial 7 (dashed = attention switch to the right ear)")
for k, (a, fs, nm) in enumerate(((z, 50, "DAC latent of the mixture (1024 x 50 Hz)"), (e, 64, "NODE_V2 e(t) (64 x 64 Hz)"))):
    i0, i1 = int(t0 * fs), int(t1 * fs)
    ax[k + 1].imshow(np.clip(zs(a)[:, i0:i1], -3, 3), aspect="auto", origin="lower", cmap="RdBu_r",
                     extent=[t0, t1, 0, a.shape[0]], interpolation="nearest")
    ax[k + 1].set_title(nm); ax[k + 1].set_ylabel("channel")
sw = np.flatnonzero(np.diff(lab.astype(int)) != 0) / 128
for a_ in ax:
    for s in sw[(sw > t0) & (sw < t1)]:
        a_.axvline(s, color="k", ls="--", lw=1)
ax[2].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(Path(__file__).parent / "zoom.png", dpi=130)
