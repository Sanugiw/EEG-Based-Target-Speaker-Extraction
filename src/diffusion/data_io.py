"""Dataset access: StimList, dichotic stimuli (left / right talker) and the EEG attention timeline.

The stimuli are dichotic: channel 0 of mixed_XXX.wav is the talker on the LEFT ear, channel 1 the
talker on the RIGHT ear, so the two clean sources are known exactly. The single-channel mixture the
diffusion model sees is their sum, y = left + right (the setting of the paper: one mixture, one
target speaker named by an embedding).

The EEG is only read for `evaluate.py --schedule eeg`, where the target talker of each window is
the ear the subject attended (179 / 184 markers), see src/neurocodec/dataset_io.py for the layout.
"""
from math import gcd

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
from scipy.signal import resample_poly

import config as C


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
    if trial_id in C.VAL_TRIALS:
        return "val"
    return "train"


# ================================================================ EEG timeline (optional)
def load_events(subj):
    """-> list per EEG trial of [(code, t_sec)] sorted by time (data itself is not needed here)."""
    eeg = sio.loadmat(str(C.EEG_DIR / subj / f"{subj}.mat"), squeeze_me=True,
                      struct_as_record=False)["EEG_new"]
    n_ch, pnts, n_trials = np.shape(eeg.data)
    if n_ch != C.N_EEG_CHANNELS or pnts != C.TRIAL_SAMPLES:
        raise ValueError(f"{subj}: EEG_new.data is {np.shape(eeg.data)}, unexpected layout")
    events = [[] for _ in range(n_trials)]
    for typ, lat, _, _, epoch in eeg.event:
        k = int(epoch) - 1
        events[k].append((int(typ), (float(lat) - 1 - k * pnts) / C.EEG_FS))
    return [sorted(e, key=lambda x: x[1]) for e in events]


def attention_timeline(events, n=C.TRIAL_SAMPLES):
    """(n,) int8 attended ear at EEG_FS: 0 left, 1 right, -1 unknown (179/184 hold until the next)."""
    vec = np.full(n, -1, np.int8)
    marks = [(t, C.LABEL_CODES[c]) for c, t in events if c in C.LABEL_CODES]
    for t, spk in marks:
        vec[int(round(t * C.EEG_FS)):] = spk
    if marks and marks[0][0] < C.LEADIN_FILL_S:
        vec[:int(round(marks[0][0] * C.EEG_FS))] = marks[0][1]
    return vec


def subject_trials(subj, stim_by_trigger):
    """[(trial_index, StimList row, timeline)] for every EEG trial of a subject."""
    out = []
    for k, ev in enumerate(load_events(subj)):
        codes = [c for c, _ in ev if c in stim_by_trigger]
        if len(codes) != 1:
            raise ValueError(f"{subj} trial {k}: expected one stimulus trigger, found {codes}")
        out.append((k, stim_by_trigger[codes[0]], attention_timeline(ev)))
    return out
