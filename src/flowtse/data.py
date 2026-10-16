"""Data: the dichotic stimuli, the true attention labels of every listen, the cache built from them,
and the 2 s windows FlowTSE trains and is evaluated on.

    python data.py            # build what is missing in cache/flowtse (~1-2 min; ECAPA-TDNN download once, ~80 MB)
    python data.py --force    # rebuild everything

Sections:
  * dataset files: StimList, dichotic wav loading, EEG event markers -> true attention segments
  * cache: 24 kHz left / right talkers, ECAPA-TDNN embeddings, listens (stimulus + attention segments)
  * windows: 2 s windows laid from the first attention marker of a listen; the target of a window is
    the talker the subject attended in it; enrollment selection
"""
import json
from math import gcd

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import config as C


# ==================================================================================================
# DATASET FILES
# ==================================================================================================
# The stimuli are dichotic: channel 0 of mixed_XXX.wav is the talker on the LEFT ear, channel 1 the
# talker on the RIGHT ear, so the two clean sources are known exactly. The mixture the model sees is
# their sum, y = left + right.
#
# A LISTEN is one EEG trial of one subject: the stimulus that was played (its trigger) and the true
# attention segments, from the 179 (attend left) / 184 (attend right) markers. They are derived exactly
# as src/saasdnet/saasd_data.py trial_info does: a marker holds until the next one or the trial end,
# the time before the first marker has no label, and the stimulus trigger's delay from the trial start
# (<= MAX_START_OFFSET EEG samples, else 0) is the audio offset.

# ================================================================ StimList / audio
def load_stimlist():
    """DataFrame of StimList with clean column names ('Trigger\\t' -> 'Trigger')."""
    df = pd.read_excel(C.STIMLIST)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def audio_path(row):
    """StimList says mix_001.wav; the folder holds mixed_001.wav."""
    return C.AUDIO_DIR / str(row["MixFile"]).replace("mix_", "mixed_")


def ear_genders(row):
    """('male', 'female') or ('female', 'male') for (left, right), from EarCondition."""
    left_male = str(row["EarCondition"]).strip().lower().startswith("left male")
    return ("male", "female") if left_male else ("female", "male")


def load_stereo(path, sr):
    """(2, N) float32 at sr: row 0 = left talker, row 1 = right talker."""
    x, fs = sf.read(str(path), always_2d=True, dtype="float32")
    if x.shape[1] != 2:
        raise ValueError(f"{path.name}: expected dichotic stereo, got {x.shape[1]} channel(s)")
    if fs != sr:
        g = gcd(int(fs), sr)
        x = resample_poly(x, sr // g, int(fs) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x.T)


def split_of(trial_id):
    if trial_id in C.TEST_TRIALS:
        return "test"
    return "val" if trial_id in C.VAL_TRIALS else "train"


# ================================================================ EEG markers -> attention segments
def load_events(subj):
    """-> list per EEG trial of [(code, sample)], sample = EEG samples from the trial start, by time."""
    eeg = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True,
                      struct_as_record=False)["EEG_new"]
    n_ch, pnts, n_trials = np.shape(eeg.data)
    if n_ch != C.N_EEG_CHANNELS or pnts != C.TRIAL_SAMPLES:
        raise ValueError(f"{subj}: EEG_new.data is {np.shape(eeg.data)}, unexpected layout")
    events = [[] for _ in range(n_trials)]
    for typ, lat, _, _, epoch in eeg.event:
        k = int(epoch) - 1
        events[k].append((int(typ), int(round(float(lat) - 1 - k * pnts))))
    return [sorted(e, key=lambda x: x[1]) for e in events]


def attention_segments(events, stim_triggers, n=C.TRIAL_SAMPLES):
    """(stimulus trigger | None, audio offset, [(start, end, side)]) of one EEG trial, in EEG samples
    from the trial start; side 0 = left, 1 = right (src/saasdnet trial_info)."""
    trigger, offset = None, 0
    for c, t in events:
        if c in stim_triggers:
            trigger, offset = c, (t if 0 <= t <= C.MAX_START_OFFSET else 0)
            break
    switches = sorted(((max(0, min(t, n)), C.LABEL_CODES[c]) for c, t in events if c in C.LABEL_CODES),
                      key=lambda x: x[0])
    segments = []
    for i, (start, side) in enumerate(switches):
        end = switches[i + 1][0] if i + 1 < len(switches) else n
        if end > start:
            segments.append((start, end, side))
    return trigger, offset, segments


def subject_listens(subj, trigger_to_trial):
    """Every labelled EEG trial of a subject -> [listen dict]; trials without a stimulus trigger or
    without 179 / 184 markers are dropped (src/saasdnet does the same)."""
    out = []
    for k, ev in enumerate(load_events(subj)):
        trigger, offset, segments = attention_segments(ev, trigger_to_trial)
        if trigger is None or not segments:
            print(f"  [warn] {subj} trial {k + 1}: {'no stimulus trigger' if trigger is None else 'no 179/184 marker'}, dropped")
            continue
        out.append(dict(subject=subj, trial=k + 1, trigger=trigger, trial_id=trigger_to_trial[trigger],
                        offset=offset, segments=[list(s) for s in segments]))
    return out


# ==================================================================================================
# CACHE: cache/flowtse
# ==================================================================================================
# sources_24k.npy  (S, 2, N) float32   left / right talker at 24 kHz (the mixture is their sum),
#                                      memory-mapped by Store, so DataLoader workers share it
# meta.npz         trial_id, trigger, split, left_gender, mix_file   per stimulus
#
# ecapa_embeddings.npz  (all L2-normalised, computed at 16 kHz on the CLEAN talker; FlowTSE itself does
#                        not use them: they give the speaker-similarity metric and enrollment diagnostics)
#     chunks       (S, 2, K, 192)  one embedding per ENROLL_S chunk, every ENROLL_HOP_S (= the
#                                  candidate enrollment chunks of the evaluation)
#     chunk_start  (K,)            chunk start times in seconds
#     full         (S, 2, 192)     embedding of the whole 60 s talker channel
#     lr_cosine    (S,)            cosine similarity of the left and right talker
#
# listens.json     one entry per labelled (subject, EEG trial): subject, trial (1-based EEG trial),
#                  trigger, trial_id (StimList TrialID), offset and segments [[start, end, side]] in
#                  EEG samples (128 Hz) from the trial start

def load_ecapa(device):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=C.ECAPA_SOURCE, savedir=str(C.ECAPA_DIR),
                                          run_opts={"device": device})


@torch.no_grad()
def embed(model, wav, device):
    """(B, N) 16 kHz waveforms -> (B, 192) L2-normalised ECAPA embeddings."""
    e = model.encode_batch(torch.as_tensor(wav, device=device)).squeeze(1)
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float32)


def build_sources():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    ecapa = load_ecapa(device)

    rows = [r for _, r in load_stimlist().iterrows() if audio_path(r).exists()]
    print(f"{len(rows)} stimuli with audio")

    src16 = [load_stereo(audio_path(r), C.SRC_SR) for r in rows]
    n16 = min(x.shape[1] for x in src16)
    n24 = n16 * C.SR // C.SRC_SR
    starts = np.arange(0.0, n16 / C.SRC_SR - C.ENROLL_S + 1e-6, C.ENROLL_HOP_S)
    L = int(C.ENROLL_S * C.SRC_SR)

    src24 = np.lib.format.open_memmap(C.SOURCES_NPY, mode="w+", dtype=np.float32, shape=(len(rows), 2, n24))
    chunks, full, cos = [], [], []
    for i, (r, x) in enumerate(zip(rows, src16)):
        x = x[:, :n16]
        src24[i] = load_stereo(audio_path(r), C.SR)[:, :n24]
        segs = np.stack([x[:, int(s * C.SRC_SR):int(s * C.SRC_SR) + L] for s in starts], 1)  # (2,K,L)
        chunks.append(embed(ecapa, segs.reshape(-1, L), device).reshape(2, len(starts), -1))
        f = embed(ecapa, x, device)
        full.append(f)
        cos.append(float(f[0] @ f[1]))
        print(f"  trial {int(r['TrialID']):3d} {audio_path(r).name}  split={split_of(int(r['TrialID'])):5s}"
              f"  L/R cosine={cos[-1]:+.3f}  rms L={x[0].std():.3f} R={x[1].std():.3f}")
    src24.flush()
    del src24

    meta = dict(trial_id=np.array([int(r["TrialID"]) for r in rows]),
                trigger=np.array([int(r["Trigger"]) for r in rows]),
                split=np.array([split_of(int(r["TrialID"])) for r in rows]),
                left_gender=np.array([ear_genders(r)[0] for r in rows]),
                mix_file=np.array([audio_path(r).name for r in rows]))
    np.savez(C.META_NPZ, **meta)
    np.savez(C.EMB_NPZ, chunks=np.stack(chunks), chunk_start=starts.astype(np.float32),
             full=np.stack(full), lr_cosine=np.array(cos, np.float32), trial_id=meta["trial_id"])
    sp = meta["split"]
    print(f"saved {C.SOURCES_NPY} ({len(rows)} stimuli, {n24 / C.SR:.1f} s each at {C.SR} Hz; "
          f"train {np.sum(sp == 'train')}, val {np.sum(sp == 'val')}, test {np.sum(sp == 'test')})")
    print(f"saved {C.EMB_NPZ} ({len(starts)} enrollment chunks per talker)")


def build_listens():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    trigger_to_trial = {int(r["Trigger"]): int(r["TrialID"]) for _, r in load_stimlist().iterrows()}
    listens = []
    for subj in C.SUBJECTS:
        ls = subject_listens(subj, trigger_to_trial)
        listens += ls
        print(f"  {subj}: {len(ls)} labelled trials, {sum(len(x['segments']) for x in ls)} attention segments")
    C.LISTENS_JSON.write_text(json.dumps(listens))
    n = {sp: sum(split_of(x["trial_id"]) == sp for x in listens) for sp in ("train", "val", "test")}
    print(f"saved {C.LISTENS_JSON} ({len(listens)} listens: {n})")


def build_cache(force=False):
    if force or not (C.SOURCES_NPY.exists() and C.META_NPZ.exists() and C.EMB_NPZ.exists()):
        build_sources()
    if force or not C.LISTENS_JSON.exists():
        build_listens()


# ==================================================================================================
# WINDOWS
# ==================================================================================================
# A window is (listen, start sample a, target side k): the mixture is left + right over [a, a + win),
# the target is talker k = the talker the subject attended there, the interferer the other talker.
# Windows are laid from the first attention marker of the listen, every `stride` (as src/saasdnet
# stream_windows); the window's side is the majority of the true labels inside it, and its purity the
# fraction of it that carries that label (< 1 when an attention switch falls inside the window).
#
# * training: stride TRAIN_STRIDE_S, windows with purity >= TRAIN_MIN_PURITY and an audible target;
#   enrollment length ~ U[ENROLL_MIN_S, ENROLL_MAX_S] at any position that does not overlap the window
#   (paper: 1-5 s from another utterance of the target speaker)
# * evaluation: stride = window (consecutive windows, stitched back into one stream per listen);
#   enrollment ENROLL_S long, starting on the 2 s grid of the ECAPA chunks (one random
#   non-overlapping chunk); the chunk's ECAPA embedding is kept for diagnostics only.
# The enrollment is clean audio of the target talker from the same stimulus; it may come from a time
# when the subject attended the other talker, which does not matter: it only names the voice.

ENR_MAX = int(C.ENROLL_MAX_S * C.SR)          # enrollment buffers are zero-padded to this length


class Store:
    """The cache: sources (memory-mapped, ~0.7 GB), metadata, ECAPA embeddings and listens."""

    def __init__(self):
        if not all(p.exists() for p in (C.SOURCES_NPY, C.META_NPZ, C.EMB_NPZ, C.LISTENS_JSON)):
            raise FileNotFoundError("cache missing: run `python data.py` first")
        self.src = np.load(C.SOURCES_NPY, mmap_mode="r")
        m, e = np.load(C.META_NPZ), np.load(C.EMB_NPZ)
        self.trial_id, self.split = m["trial_id"], m["split"]
        self.left_gender, self.mix_file = m["left_gender"], m["mix_file"]
        self.chunks, self.chunk_start = e["chunks"], e["chunk_start"]
        self.full, self.lr_cosine = e["full"], e["lr_cosine"]
        self.n = self.src.shape[-1]
        by_trial = self.by_trial()
        self.all_listens = [dict(x, stim=by_trial[x["trial_id"]]) for x in json.loads(C.LISTENS_JSON.read_text())
                            if x["trial_id"] in by_trial]

    def idx(self, split):
        return np.flatnonzero(self.split == split)

    def by_trial(self):
        return {int(t): i for i, t in enumerate(self.trial_id)}

    def listens(self, split, subjects=None):
        """Listens of the split's stimuli, by subject then EEG trial."""
        out = [x for x in self.all_listens if self.split[x["stim"]] == split
               and (subjects is None or x["subject"] in subjects)]
        return sorted(out, key=lambda x: (C.SUBJECTS.index(x["subject"]), x["trial"]))

    def gender(self, s, side):
        g = str(self.left_gender[s])
        return g if side == 0 else ("female" if g == "male" else "male")

    def wave(self, s, side, a, n):
        return np.array(self.src[s, side, a:a + n], dtype=np.float32)

    # ------------------------------------------------------------- enrollment
    def eval_enrollment(self, s, side, start, win, rng, enroll_s=C.ENROLL_S):
        """(start sample, length, ECAPA chunk embedding) of a clean chunk of talker `side` on the 2 s
        grid that does not overlap [start, start+win)."""
        a = start / C.SR - C.ENROLL_GAP_S
        b = (start + win) / C.SR + C.ENROLL_GAP_S
        cs = self.chunk_start
        ok = np.flatnonzero(((cs + enroll_s <= a) | (cs >= b)) & (cs + enroll_s <= self.n / C.SR))
        if len(ok) == 0:                                   # window longer than the trial allows
            ok = np.flatnonzero(cs + enroll_s <= self.n / C.SR)
        k = int(rng.choice(ok))
        return int(round(cs[k] * C.SR)), int(round(enroll_s * C.SR)), self.chunks[s, side, k]

    def train_enrollment(self, start, win, rng):
        """(start sample, length) of a random-length clean chunk that does not overlap [start, start+win)."""
        le = int(rng.uniform(C.ENROLL_MIN_S, C.ENROLL_MAX_S) * C.SR)
        gap = int(C.ENROLL_GAP_S * C.SR)
        before = max(0, start - gap - le + 1)              # starts in [0, before)
        after0 = start + win + gap
        after = max(0, self.n - le - after0 + 1)           # starts in [after0, after0 + after)
        if before + after == 0:
            return int(rng.integers(0, self.n - le + 1)), le
        u = int(rng.integers(0, before + after))
        return (u if u < before else after0 + u - before), le


def listen_windows(store, listen, win, stride):
    """Windows of one listen from its first attention marker (src/saasdnet stream_windows), as dicts
    with the audio start sample, the majority side, its purity and the per-EEG-sample labels."""
    lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
    for a, b, side in listen["segments"]:
        lab[a:b] = side
    win_eeg, stride_eeg = round(win / C.SR * C.EEG_FS), round(stride / C.SR * C.EEG_FS)
    s = listen["stim"]
    out, pos = [], listen["segments"][0][0]
    while pos + win_eeg <= C.TRIAL_SAMPLES:
        seg = lab[pos:pos + win_eeg]
        known = seg[seg >= 0]
        start = int(round((pos - listen["offset"]) / C.EEG_FS * C.SR))
        if len(known) and 0 <= start and start + win <= store.n:
            cnt = np.bincount(known, minlength=2)
            side = int(cnt.argmax())
            out.append(dict(stim=s, trial_id=listen["trial_id"], subject=listen["subject"], eeg_trial=listen["trial"],
                            win_idx=len(out), start=start, side=side, label_purity=float(cnt.max() / cnt.sum()),
                            labels=seg.copy()))
        pos += stride_eeg
    return out


class TrainWindows(Dataset):
    """Every training window of every listen of the split's stimuli (stride TRAIN_STRIDE_S, purity >=
    TRAIN_MIN_PURITY, audible target); one epoch is one pass over them.

    Returns waveforms at 24 kHz: target (WIN,), interferer (WIN,), enrollment (ENR_MAX,) zero-padded,
    and the enrollment length in samples.
    """

    def __init__(self, store, split="train", win=C.WIN, stride=int(C.TRAIN_STRIDE_S * C.SR), seed=C.SEED):
        self.st, self.win, self.seed = store, win, seed
        ws = [w for x in store.listens(split) for w in listen_windows(store, x, win, stride)
              if w["label_purity"] >= C.TRAIN_MIN_PURITY]
        self.items = [(w["stim"], w["start"], w["side"]) for w in ws
                      if store.wave(w["stim"], w["side"], w["start"], win).std() > C.TRAIN_MIN_REF_RMS]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2 ** 31))
        st = self.st
        s, a, side = self.items[i]
        tgt = st.wave(s, side, a, self.win)
        itf = st.wave(s, 1 - side, a, self.win)
        if C.AUG_REL_GAIN_DB > 0:
            itf = itf * np.float32(10 ** (rng.uniform(-C.AUG_REL_GAIN_DB, C.AUG_REL_GAIN_DB) / 20))
        e0, le = st.train_enrollment(a, self.win, rng)
        enr = np.zeros(ENR_MAX, np.float32)
        enr[:le] = st.wave(s, side, e0, le)
        return torch.from_numpy(tgt), torch.from_numpy(itf), torch.from_numpy(enr), le


def eval_windows(store, split, win, enroll_s=C.ENROLL_S, seed=C.SEED, subjects=None, stride=None):
    """Windows over every listen of a split, from its first attention marker, every `stride` samples
    (default: the window length, consecutive windows, as for the training validation), each with the attended talker
    as target and a clean ENROLL_S enrollment of that talker.

    Returns a list of window dicts, listen by listen, so the windows of one listen can be stitched back
    into a single stream that follows the subject's attention.
    """
    rng = np.random.default_rng(seed)
    out = []
    for x in store.listens(split, subjects):
        for w in listen_windows(store, x, win, stride or win):
            e0, le, emb = store.eval_enrollment(w["stim"], w["side"], w["start"], win, rng, enroll_s)
            out.append(dict(w, enr_start=e0, enr_len=le, emb=emb))
    return out


def listen_labels(listen, start, n):
    """(n,) int8 attended side of every audio sample in [start, start + n) of a listen (-1 = no label)."""
    lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
    for a, b, side in listen["segments"]:
        lab[a:b] = side
    eeg = (np.arange(start, start + n) * C.EEG_FS) // C.SR + listen["offset"]
    return lab[np.clip(eeg, 0, C.TRIAL_SAMPLES - 1)]


def listen_segments(listen, start, n):
    """The true attention segments of a listen inside the audio span [start, start + n), as
    (first sample, end sample, side) relative to `start`."""
    out = []
    for a, b, side in listen["segments"]:
        sa = int(round((a - listen["offset"]) / C.EEG_FS * C.SR)) - start
        sb = int(round((b - listen["offset"]) / C.EEG_FS * C.SR)) - start
        sa, sb = max(sa, 0), min(sb, n)
        if sb > sa:
            out.append((sa, sb, side))
    return out


def batch_waves(store, wins, win):
    """Window dicts -> target (B, win), interferer (B, win), enrollment (B, max_len), enrollment lengths (B,)."""
    tgt = np.stack([store.wave(w["stim"], w["side"], w["start"], win) for w in wins])
    itf = np.stack([store.wave(w["stim"], 1 - w["side"], w["start"], win) for w in wins])
    lens = np.array([w["enr_len"] for w in wins])
    enr = np.zeros((len(wins), lens.max()), np.float32)
    for i, w in enumerate(wins):
        enr[i, :w["enr_len"]] = store.wave(w["stim"], w["side"], w["enr_start"], w["enr_len"])
    return torch.from_numpy(tgt), torch.from_numpy(itf), torch.from_numpy(enr), torch.from_numpy(lens)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Build the missing parts of cache/flowtse (sources + ECAPA, listens).")
    p.add_argument("--force", action="store_true", help="rebuild everything")
    build_cache(p.parse_args().force)
