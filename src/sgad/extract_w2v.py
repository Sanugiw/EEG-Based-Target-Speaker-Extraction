"""
Speech features for SGAD exactly as in the paper (Sec. 3.1): hidden states of the 14th layer of a pretrained
wav2vec 2.0 model, reduced to 64 dimensions with PCA and resampled to 128 Hz - one feature stream per ear
(AASD wavs are stereo: channel 0 = left-ear speaker, channel 1 = right-ear speaker).

Not specified in the paper (choices made here):
  * checkpoint: facebook/wav2vec2-large-xlsr-53 (multilingual, 24 layers; same as ../saasdnet)
  * PCA fitted on the frames of every stimulus (unsupervised, audio only), PCA outputs z-scored per dimension
  * frame times (n * 320 + 200) / 16 kHz, linear interpolation onto the 128 Hz EEG grid

Writes <cache>/sgad/speech_w2v.npz : {trigger code: (2, 64, n_samples) float32}

    python src/sgad/extract_w2v.py
"""

import argparse
import os
import re

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile
from sklearn.decomposition import PCA

import sgad_config as cfg

SR = 16000


def load_stim_list(path):
    import openpyxl
    rows = list(openpyxl.load_workbook(path, data_only=True).active.iter_rows(values_only=True))
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    idx = {h: i for i, h in enumerate(head)}
    return {str(int(float(str(r[idx["Trigger"]]).strip()))): str(r[idx["MixFile"]]).strip()
            for r in rows[1:] if r[0] is not None and r[idx["Trigger"]] is not None}


def wav_path(audio_root, mix_file):
    n = int(re.search(r"(\d+)", mix_file).group(1))
    for c in (f"mixed_{n:03d}.wav", f"mix_{n:03d}.wav", mix_file):
        if os.path.exists(os.path.join(audio_root, c)):
            return os.path.join(audio_root, c)
    return None


def load_stereo(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1.0)
    if sr != SR:
        x = signal.resample_poly(x, SR, sr, axis=0).astype(np.float32)
    return x[:, 0], x[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_root", default=os.path.join(cfg.ROOT, "dataset", "audio"))
    ap.add_argument("--model", default=cfg.W2V_MODEL)
    ap.add_argument("--layer", type=int, default=cfg.W2V_LAYER)
    ap.add_argument("--dim", type=int, default=cfg.SPEECH_DIM)
    ap.add_argument("--n_samples", type=int, default=7680, help="EEG samples per trial (60 s at 128 Hz)")
    ap.add_argument("--out", default=cfg.SPEECH_FILE_W2V)
    args = ap.parse_args()

    from transformers import Wav2Vec2Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Model.from_pretrained(args.model)
    model.encoder.layers = model.encoder.layers[: args.layer]       # hidden_states[layer] = output of block `layer`
    model = model.to(device).eval()

    stim = load_stim_list(cfg.STIM_LIST)
    raw = {}
    for code, mix in sorted(stim.items(), key=lambda kv: int(kv[0])):
        p = wav_path(args.audio_root, mix)
        if p is None:
            print(f"[warn] no wav for trigger {code} ({mix})")
            continue
        chans = []
        for wav in load_stereo(p):
            x = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)
            with torch.no_grad():
                h = model(torch.from_numpy(x)[None].to(device), output_hidden_states=True).hidden_states[args.layer]
            chans.append(h[0].float().cpu().numpy())                    # (frames, 1024)
        raw[code] = chans
        print(f"  wav2vec layer {args.layer}: trigger {code} ({os.path.basename(p)}) {chans[0].shape}")

    allf = np.concatenate([c for chans in raw.values() for c in chans])
    pca = PCA(n_components=args.dim, random_state=0).fit(allf[::2])
    print(f"PCA({args.dim}) explained variance {pca.explained_variance_ratio_.sum():.3f}")
    proj = pca.transform(allf)
    mu, sd = proj.mean(0), proj.std(0) + 1e-6

    t_eeg = np.arange(args.n_samples) / cfg.FS
    feats = {}
    for code, chans in raw.items():
        out = []
        for h in chans:
            z = (pca.transform(h) - mu) / sd                            # (frames, 64)
            times = (np.arange(len(z)) * 320 + 200) / SR
            out.append(np.stack([np.interp(t_eeg, times, z[:, d]) for d in range(z.shape[1])]))
        feats[code] = np.stack(out).astype(np.float32)                 # (2, 64, n_samples)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **feats)
    print(f"Saved {len(feats)} stimuli -> {args.out}")


if __name__ == "__main__":
    main()
