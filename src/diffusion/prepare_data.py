"""Build cache/diffusion: 8 kHz left/right talkers + ECAPA-TDNN enrollment embeddings.

    python prepare_data.py            (~1 min on GPU; downloads ECAPA-TDNN once, ~80 MB)

sources_8k.npz
    src        (S, 2, N) float32   left / right talker at 8 kHz (the mixture is their sum)
    trial_id, trigger, split, left_gender, mix_file   per stimulus

ecapa_embeddings.npz  (all embeddings L2-normalised, computed at 16 kHz on the CLEAN talker)
    chunks       (S, 2, K, 192)  one embedding per ENROLL_S chunk, every ENROLL_HOP_S
    chunk_start  (K,)            chunk start times in seconds
    full         (S, 2, 192)     embedding of the whole 60 s talker channel
    lr_cosine    (S,)            cosine similarity of the left and right talker (paper Fig. 3)
"""
import numpy as np
import torch

import config as C
import data_io as D


def load_ecapa(device):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=C.ECAPA_SOURCE, savedir=str(C.ECAPA_DIR),
                                          run_opts={"device": device})


@torch.no_grad()
def embed(model, wav, device):
    """(B, N) 16 kHz waveforms -> (B, 192) L2-normalised ECAPA embeddings."""
    e = model.encode_batch(torch.as_tensor(wav, device=device)).squeeze(1)
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float32)


def main():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    ecapa = load_ecapa(device)

    rows = [r for _, r in D.load_stimlist().iterrows() if D.audio_path(r).exists()]
    print(f"{len(rows)} stimuli with audio")

    src16 = [D.load_stereo(D.audio_path(r), C.SRC_SR) for r in rows]
    n16 = min(x.shape[1] for x in src16)
    n8 = n16 * C.SR // C.SRC_SR
    starts = np.arange(0.0, n16 / C.SRC_SR - C.ENROLL_S + 1e-6, C.ENROLL_HOP_S)
    L = int(C.ENROLL_S * C.SRC_SR)

    src8, chunks, full, cos = [], [], [], []
    for r, x in zip(rows, src16):
        x = x[:, :n16]
        src8.append(D.load_stereo(D.audio_path(r), C.SR)[:, :n8])
        segs = np.stack([x[:, int(s * C.SRC_SR):int(s * C.SRC_SR) + L] for s in starts], 1)  # (2,K,L)
        chunks.append(embed(ecapa, segs.reshape(-1, L), device).reshape(2, len(starts), -1))
        f = embed(ecapa, x, device)
        full.append(f)
        cos.append(float(f[0] @ f[1]))
        print(f"  trial {int(r['TrialID']):3d} {D.audio_path(r).name}  split={D.split_of(int(r['TrialID'])):5s}"
              f"  L/R cosine={cos[-1]:+.3f}  rms L={x[0].std():.3f} R={x[1].std():.3f}")

    meta = dict(trial_id=np.array([int(r["TrialID"]) for r in rows]),
                trigger=np.array([int(r["Trigger"]) for r in rows]),
                split=np.array([D.split_of(int(r["TrialID"])) for r in rows]),
                left_gender=np.array([D.ear_genders(r)[0] for r in rows]),
                mix_file=np.array([D.audio_path(r).name for r in rows]))
    np.savez(C.SOURCES_NPZ, src=np.stack(src8), **meta)
    np.savez(C.EMB_NPZ, chunks=np.stack(chunks), chunk_start=starts.astype(np.float32),
             full=np.stack(full), lr_cosine=np.array(cos, np.float32), trial_id=meta["trial_id"])
    sp = meta["split"]
    print(f"saved {C.SOURCES_NPZ} ({len(rows)} stimuli, {n8 / C.SR:.1f} s each; "
          f"train {np.sum(sp == 'train')}, val {np.sum(sp == 'val')}, test {np.sum(sp == 'test')})")
    print(f"saved {C.EMB_NPZ} ({len(starts)} enrollment chunks per talker)")


if __name__ == "__main__":
    main()
