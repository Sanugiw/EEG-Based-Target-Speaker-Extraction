"""Windows of the cached stimuli: random 2 s training crops and fixed, scheduled evaluation windows.

A window is (stimulus s, start sample a, target side k). Its target is talker k, the interferer the
other talker, the mixture their sum, and the conditioning vector e_ts an ECAPA-TDNN embedding of
the target talker computed on CLEAN enrollment audio that does not overlap the window.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C


class Store:
    """The cache in memory (~240 MB): sources, metadata and enrollment embeddings."""

    def __init__(self):
        if not C.SOURCES_NPZ.exists() or not C.EMB_NPZ.exists():
            raise FileNotFoundError("cache missing: run `python prepare_data.py` first")
        s, e = np.load(C.SOURCES_NPZ), np.load(C.EMB_NPZ)
        self.src = s["src"]
        self.trial_id, self.split = s["trial_id"], s["split"]
        self.left_gender, self.mix_file = s["left_gender"], s["mix_file"]
        self.chunks, self.chunk_start = e["chunks"], e["chunk_start"]
        self.full, self.lr_cosine = e["full"], e["lr_cosine"]
        self.n = self.src.shape[-1]

    def idx(self, split):
        return np.flatnonzero(self.split == split)

    def by_trial(self):
        return {int(t): i for i, t in enumerate(self.trial_id)}

    def gender(self, s, side):
        g = str(self.left_gender[s])
        return g if side == 0 else ("female" if g == "male" else "male")

    def enrollment(self, s, side, start, win, mode, rng):
        """ECAPA embedding of talker `side` of stimulus s from chunks not overlapping [start, start+win)."""
        a = start / C.SR - C.ENROLL_GAP_S
        b = (start + win) / C.SR + C.ENROLL_GAP_S
        cs = self.chunk_start
        ok = np.flatnonzero((cs + C.ENROLL_S <= a) | (cs >= b))
        if len(ok) == 0:                                   # window longer than the trial allows
            ok = np.arange(len(cs))
        if mode == "chunk":
            return self.chunks[s, side, rng.choice(ok)]
        if mode == "mean":
            e = self.chunks[s, side, ok].mean(0)
            return e / (np.linalg.norm(e) + 1e-8)
        if mode == "full":                                 # includes the window itself (leaky)
            return self.full[s, side]
        raise ValueError(mode)


class TrainCrops(Dataset):
    """Random windows of the training stimuli with a random target side (endless, epoch = length)."""

    def __init__(self, store, split="train", length=10 ** 7, win=C.WIN, seed=C.SEED):
        self.st, self.ids, self.len, self.win, self.seed = store, store.idx(split), length, win, seed

    def __len__(self):
        return self.len

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2 ** 31))
        st = self.st
        for _ in range(20):                                # redraw ~silent targets
            s = int(rng.choice(self.ids))
            a = int(rng.integers(0, st.n - self.win + 1))
            side = int(rng.integers(0, 2))
            tgt = st.src[s, side, a:a + self.win]
            if tgt.std() > C.TRAIN_MIN_REF_RMS:
                break
        itf = st.src[s, 1 - side, a:a + self.win]
        if C.AUG_REL_GAIN_DB > 0:
            itf = itf * 10 ** (rng.uniform(-C.AUG_REL_GAIN_DB, C.AUG_REL_GAIN_DB) / 20)
        emb = st.enrollment(s, side, a, self.win, "chunk", rng)
        return (torch.from_numpy(np.ascontiguousarray(tgt)), torch.from_numpy(np.ascontiguousarray(itf)),
                torch.from_numpy(np.ascontiguousarray(emb)))


def schedule_sides(n_win, schedule, rng, first=0):
    """Target side per consecutive window: 'alternate' L,R,L,R..., 'left', 'right', 'random'."""
    if schedule == "alternate":
        return [(first + w) % 2 for w in range(n_win)]
    if schedule == "left":
        return [0] * n_win
    if schedule == "right":
        return [1] * n_win
    if schedule == "random":
        return [int(v) for v in rng.integers(0, 2, n_win)]
    raise ValueError(schedule)


def eval_windows(store, split, win, schedule, enroll=C.EVAL_ENROLL, seed=C.SEED, first=0):
    """Consecutive non-overlapping windows over every stimulus of a split with scheduled targets.

    Returns a list of dicts (one per window); the stimulus is tiled from t=0 so the windows of one
    stimulus can be stitched back into a single stream whose target talker changes every window.
    """
    rng = np.random.default_rng(seed)
    out = []
    for s in store.idx(split):
        n_win = store.n // win
        for w, side in enumerate(schedule_sides(n_win, schedule, rng, first)):
            a = w * win
            out.append(dict(stim=int(s), trial_id=int(store.trial_id[s]), win_idx=w, start=a, side=side,
                            emb=store.enrollment(s, side, a, win, enroll, rng)))
    return out


def eeg_windows(store, subject, split, win, enroll=C.EVAL_ENROLL, seed=C.SEED):
    """Windows whose target is the ear the subject attended (majority of the 179/184 timeline)."""
    import data_io as D
    rng = np.random.default_rng(seed)
    stim = {int(r["Trigger"]): r for _, r in D.load_stimlist().iterrows()}
    by_trial = store.by_trial()
    win_eeg = int(round(win / C.SR * C.EEG_FS))
    out = []
    for k, row, tl in D.subject_trials(subject, stim):
        s = by_trial.get(int(row["TrialID"]))
        if s is None or store.split[s] != split:
            continue
        for w in range(store.n // win):
            lab = tl[w * win_eeg:(w + 1) * win_eeg]
            known = lab[lab >= 0]
            if len(known) < C.MIN_KNOWN_FRAC * len(lab):
                continue
            side = int(np.round(known.mean()))
            purity = float(np.mean(known == side))
            a = w * win
            out.append(dict(stim=int(s), trial_id=int(store.trial_id[s]), eeg_trial=k, win_idx=w,
                            start=a, side=side, label_purity=purity,
                            emb=store.enrollment(s, side, a, win, enroll, rng)))
    return out


def batch_waves(store, wins, win):
    """List of window dicts -> (target, interferer, embedding) tensors (B, win), (B, win), (B, 192)."""
    tgt = np.stack([store.src[w["stim"], w["side"], w["start"]:w["start"] + win] for w in wins])
    itf = np.stack([store.src[w["stim"], 1 - w["side"], w["start"]:w["start"] + win] for w in wins])
    emb = np.stack([w["emb"] for w in wins])
    return torch.from_numpy(tgt), torch.from_numpy(itf), torch.from_numpy(emb)
