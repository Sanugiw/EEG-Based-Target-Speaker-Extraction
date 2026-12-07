"""wav2vec 2.0 speech features for Encoder_NODE: several hidden layers, one stream per ear (clean talker).

    python speech_w2v.py                       # XLSR-53, layers 6 10 14 18 -> cache/Encoder_NODE/speech_w2v<L>.npz
    python speech_w2v.py --layers 14 --dim 32

Then train with --speech w2v<L>, e.g.  python train.py --stage 1 --core gru --speech w2v14

  model     facebook/wav2vec2-large-xlsr-53 (multilingual incl. Mandarin, 24 layers; already in the HF cache,
            the same checkpoint as src/sgad and src/saasdnet). The full model runs on the whole 60 s of each ear
            channel, normalised to zero mean / unit variance; hidden_states[L] = output of transformer block L
            (before the final layer norm, so every layer is treated alike).
  reduce    PCA to --dim components fitted on TRAIN stimuli only (both ears), then z-scored with train statistics
  resample  frame centres (n * 320 + 200) / 16 kHz -> linear interpolation onto the 128 Hz EEG grid
Output: {trigger: (2, dim, 7680) float16}, ~120 MB per layer at dim 64. Only stimuli that were presented.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.decomposition import PCA

import config as C
from data import audio_path, load_stereo, load_stimlist

MODEL = "facebook/wav2vec2-large-xlsr-53"


def concat(parts, name):
    """Stack the first DIMS features of several speech caches -> speech_<name>.npz. Every source is already
    z-scored per feature, so the parts share one scale."""
    srcs = []
    for p in parts:
        src, dims = p.split(":")
        path = {"mel": C.SHARED_MEL, "env": C.CACHE_DIR / "env_feats.npz"}.get(src, C.CACHE_DIR / f"speech_{src}.npz")
        srcs.append((np.load(path), int(dims)))
    keys = sorted(set.intersection(*(set(z.files) for z, _ in srcs)), key=int)
    feats = {k: np.concatenate([z[k][:, :d] for z, d in srcs], 1).astype(np.float16) for k in keys}
    out = C.CACHE_DIR / f"speech_{name or ''.join(p.split(':')[0] for p in parts)}.npz"
    np.savez(out, **feats)
    print(f"{' + '.join(parts)} -> {out.name}: {len(feats)} stimuli, {next(iter(feats.values())).shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 10, 14, 18])
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--prefix", default="w2v", help="cache name: speech_<prefix><layer>.npz")
    ap.add_argument("--concat", nargs="+", default=None, metavar="NAME:DIMS",
                    help="no extraction: stack the first DIMS features of existing caches, e.g. env:16 w2v14:16 "
                         "(PCA components are nested, so w2v14:16 = a 16-component PCA)")
    ap.add_argument("--name", default=None, help="with --concat: output speech_<name>.npz")
    args = ap.parse_args()
    if args.concat:
        return concat(args.concat, args.name)

    from transformers import Wav2Vec2Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2Model.from_pretrained(args.model).to(device).eval()

    with open(C.CACHE_DIR / "listens.json") as f:
        listens = json.load(f)
    split_of = {l["trigger"]: l["split"] for l in listens}
    stim = load_stimlist()
    triggers = sorted(split_of)
    raw = {L: {} for L in args.layers}                      # layer -> trigger -> [(frames, 1024) per ear], float16
    t0 = time.time()
    for trg in triggers:
        x = load_stereo(audio_path(stim[trg]["mix_file"]))  # (2, N) at 16 kHz: row 0 = left talker
        per_layer = {L: [] for L in args.layers}
        for wav in x:
            w = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)
            with torch.no_grad():
                hs = model(torch.from_numpy(w)[None].to(device), output_hidden_states=True).hidden_states
            for L in args.layers:
                per_layer[L].append(hs[L][0].cpu().numpy().astype(np.float16))
        for L in args.layers:
            raw[L][trg] = per_layer[L]
    print(f"wav2vec: {len(triggers)} stimuli x 2 ears in {time.time() - t0:.0f} s")

    t_eeg = np.arange(C.TRIAL_SAMPLES) / C.EEG_FS
    train = [t for t in triggers if split_of[t] == "train"]
    for L in args.layers:
        fit = np.concatenate([h[::2] for t in train for h in raw[L][t]]).astype(np.float32)
        pca = PCA(n_components=args.dim, random_state=0).fit(fit)
        proj = pca.transform(fit)
        mu, sd = proj.mean(0), proj.std(0) + 1e-6
        feats = {}
        for trg in triggers:
            ears = []
            for h in raw[L][trg]:
                z = (pca.transform(h.astype(np.float32)) - mu) / sd
                times = (np.arange(len(z)) * 320 + 200) / C.SR
                ears.append(np.stack([np.interp(t_eeg, times, z[:, d]) for d in range(args.dim)]))
            feats[str(trg)] = np.stack(ears).astype(np.float16)
        out = C.CACHE_DIR / f"speech_{args.prefix}{L}.npz"
        np.savez(out, **feats)
        print(f"layer {L}: PCA({args.dim}) on {len(train)} train stimuli explains "
              f"{pca.explained_variance_ratio_.sum():.3f} -> {out.name}")


if __name__ == "__main__":
    main()
