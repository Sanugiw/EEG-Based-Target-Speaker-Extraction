"""Windowed dataset over cache/neurocodec (built by prepare_data.py).

One item = one 4 s window:
    eeg    (62, 512)  float32, 128 Hz, already pre-processed
    mix    (64000,)   float32, mono mixture = model input to the frozen DAC encoder
    ref    (64000,)   float32, clean waveform of whoever is attended at that instant (target)
    state  (200,)     int64,   attended ear per codec frame, -1 = unknown (ignored in the loss)
    subj   int,  has_switch bool,  trial_id int,  t0 float

Trials are stored continuously and cut here, so the 4x overlap of a 1 s hop costs no disk.
Training draws random start offsets (not just multiples of the hop) and over-samples windows that
contain a switch, because those are the ones the static-target reference model never had to solve.
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
import config as C
from dataset_io import attention_gains, nearest_resample


def load_index(path=None):
    path = path or C.INDEX_JSON
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python prepare_data.py")
    return json.loads(path.read_text())


def split_records(index, split, val_trials=None, test_trials=None, holdout_subjects=None):
    """Split by TrialID (stimulus-disjoint) and optionally by subject."""
    val_trials = set(C.VAL_TRIALS if val_trials is None else val_trials)
    test_trials = set(C.TEST_TRIALS if test_trials is None else test_trials)
    hold = set(C.HOLDOUT_SUBJECTS if holdout_subjects is None else holdout_subjects)
    out = []
    for r in index:
        if r["trial_id"] in test_trials or r["subject"] in hold:
            tag = "test"
        elif r["trial_id"] in val_trials:
            tag = "val"
        else:
            tag = "train"
        if tag == split:
            out.append(r)
    return out


class WindowDataset(Dataset):
    def __init__(self, records, train=True, epoch_len=None, switch_oversample=0.0, seed=0):
        self.recs = records
        self.train = train
        self.switch_oversample = switch_oversample
        self.seed = seed
        self._rng = None                                # created per worker on first use
        self.hop_eeg = int(C.HOP_S * C.EEG_FS)
        self._mm = {}                                   # memmap cache (lazy, per worker)

        # deterministic grid of windows (used for val/test and as the sampling pool for training).
        # Windows whose attended speaker is largely unknown are dropped: their target would be
        # silence, which is wrong supervision and a meaningless SI-SDR reference.
        self.grid = []                                  # (rec_idx, eeg_start, has_switch)
        self.n_dropped = 0
        for i, r in enumerate(records):
            spk = self._spk(r)
            for st in range(0, max(r["n_eeg"] - C.EEG_WIN, 0) + 1, self.hop_eeg):
                seg = spk[st:st + C.EEG_WIN]
                f0, f1 = (seg == 0).mean(), (seg == 1).mean()
                if f0 + f1 < C.MIN_KNOWN_FRAC:
                    self.n_dropped += 1
                    continue
                self.grid.append((i, st, bool(min(f0, f1) > 0.05)))
        self.switch_idx = [k for k, g in enumerate(self.grid) if g[2]]
        self.stable_idx = [k for k, g in enumerate(self.grid) if not g[2]]
        self.epoch_len = epoch_len or len(self.grid)

    # ---------------------------------------------------------------- io
    def _mmap(self, path):
        if path not in self._mm:
            self._mm[path] = np.load(path, mmap_mode="r")
        return self._mm[path]

    def _spk(self, r):
        return np.asarray(self._mmap(C.EEG_CACHE / r["spk"]))

    def __len__(self):
        return self.epoch_len

    @property
    def rng(self):
        """One generator per worker, created once and advanced from then on.

        Seeding it per item would make every worker draw the same windows, and re-seeding it each
        epoch would replay the same ones; carrying the state forward gives fresh windows instead.
        """
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0])
        return self._rng

    def _pick(self, i):
        """-> (record, eeg_start). Training: random window, switch-over-sampled."""
        if not self.train:
            # evaluate on a subset spread evenly over the grid: the grid is ordered by subject, so
            # its first windows would all come from one subject
            k = int(i * len(self.grid) / self.epoch_len) % len(self.grid)
            ri, st, _ = self.grid[k]
            return self.recs[ri], st
        rng = self.rng
        pool = self.switch_idx if (self.switch_idx and rng.random() < self.switch_oversample) \
            else (self.stable_idx or self.switch_idx)
        ri, st, _ = self.grid[pool[rng.integers(len(pool))]]
        r = self.recs[ri]
        jitter = int(rng.integers(-self.hop_eeg // 2, self.hop_eeg // 2 + 1))
        return r, int(np.clip(st + jitter, 0, max(r["n_eeg"] - C.EEG_WIN, 0)))

    def __getitem__(self, i):
        r, st = self._pick(i)
        eeg = np.array(self._mmap(C.EEG_CACHE / r["eeg"])[:, st:st + C.EEG_WIN], np.float32)
        spk = np.array(self._spk(r)[st:st + C.EEG_WIN], np.int64)

        a0 = int(round(st / C.EEG_FS * r["sr"]))
        aud = self._mmap(C.AUDIO_CACHE / f"{r['audio']}.npy")       # (3, N) mix/src0/src1
        a1 = min(a0 + C.AUD_WIN, aud.shape[1])
        mix = np.zeros(C.AUD_WIN, np.float32)
        s0 = np.zeros(C.AUD_WIN, np.float32)
        s1 = np.zeros(C.AUD_WIN, np.float32)
        mix[:a1 - a0] = aud[0, a0:a1]
        s0[:a1 - a0] = aud[1, a0:a1]
        s1[:a1 - a0] = aud[2, a0:a1]

        # attended reference at audio rate, cross-faded at the switch
        g0, g1 = attention_gains(spk, C.AUD_WIN, r["sr"])
        ref = g0 * s0 + g1 * s1
        other = g1 * s0 + g0 * s1                          # the ignored talker, for evaluation

        # attended speaker per codec frame (targets for the auxiliary state head)
        state = np.ascontiguousarray(nearest_resample(spk, C.LAT_WIN))
        f0, f1 = float((spk == 0).mean()), float((spk == 1).mean())

        return {
            "eeg": torch.from_numpy(eeg), "mix": torch.from_numpy(mix), "ref": torch.from_numpy(ref),
            "other": torch.from_numpy(other),
            "state": torch.from_numpy(state), "subj": int(r["subject_idx"]),
            "has_switch": bool(min(f0, f1) > 0.05), "trial_id": int(r["trial_id"]),
            "t0": float(st / C.EEG_FS),
            "ref_rms": float(np.sqrt((ref ** 2).mean())),   # metrics skip ~silent references
        }


def make_loaders(batch_size=None, workers=None, seed=None):
    index = load_index()
    bs = batch_size or C.BATCH_SIZE
    nw = C.NUM_WORKERS if workers is None else workers
    seed = C.SEED if seed is None else seed
    tr = WindowDataset(split_records(index, "train"), True, C.STEPS_PER_EPOCH * bs,
                       C.SWITCH_OVERSAMPLE, seed)
    va = WindowDataset(split_records(index, "val"), False, C.VAL_STEPS * bs, seed=seed + 1)
    kw = dict(num_workers=nw, pin_memory=True, drop_last=False,
              persistent_workers=nw > 0, prefetch_factor=2 if nw > 0 else None)
    return (torch.utils.data.DataLoader(tr, bs, shuffle=False, **kw),
            torch.utils.data.DataLoader(va, bs, shuffle=False, **kw), tr, va)


if __name__ == "__main__":
    index = load_index()
    for s in ("train", "val", "test"):
        recs = split_records(index, s)
        ds = WindowDataset(recs, train=False)
        n_sw = len(ds.switch_idx)
        print(f"{s:5s}: {len(recs):4d} trials  {len(ds.grid):6d} windows  "
              f"{n_sw} with a switch ({100 * n_sw / max(len(ds.grid), 1):.0f}%)  "
              f"subjects={len(set(r['subject'] for r in recs))}")
        if s == "train":
            b = ds[0]
            print("   item:", {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in b.items()})
