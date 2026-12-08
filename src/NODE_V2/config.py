"""NODE_V2 configuration: a causal EEG encoder built for later fusion with a single-channel mixture.

Time branch (fast, "which talker"): e(t) at 64 Hz, the keys/values of a future cross-attention fusion.
Spectral branch (slow, "when does attention switch"): mirror-invariant switch state -> hazard h(t).
Every decision uses windows of at least MIN_WIN_S = 2 s.

Run everything from this folder:  cd src/NODE_V2 ; PY=../../.venv/bin/python
"""
from pathlib import Path

# ================================================================ paths
ROOT = Path(__file__).resolve().parents[2]
EEG_DIR = ROOT / "dataset" / "eeg"
AUDIO_DIR = ROOT / "dataset" / "audio"              # mixed_NNN.wav, dichotic: ch0 = left talker, ch1 = right
STIMLIST = ROOT / "dataset" / "StimList.xlsx"
NODE_CACHE = ROOT / "cache" / "Encoder_NODE"        # READ ONLY: eeg_S<n>.npy (EA-aligned) + listens.json
SHARED_MEL = ROOT / "cache" / "audio_feats.npz"     # 28-band log-Mel per ear at 128 Hz (src/saasdnet/prepare_data.py)
POSITIONS = ROOT / "cache" / "lateral_gat" / "positions.npy"   # (62, 3) metres, REVE position bank, mirror-symmetric
CACHE_DIR = ROOT / "cache" / "NODE_V2"              # audio64.npz: mono-mixture / left / right log-Mel at 64 Hz
CKPT_DIR = ROOT / "checkpoints" / "NODE_V2"         # <run>/stage<k>_{last,best}.pt
OUT_DIR = ROOT / "results" / "NODE_V2"
BASELINE_DIR = ROOT / "results" / "Encoder_NODE"    # earlier encoders, for the comparison table

# ================================================================ dataset facts
EEG_FS = 128
TRIAL_SAMPLES = 7680
N_CH = 62
SR = 16000
METRIC_SR = 8000
SUBJECTS = [f"S{i}" for i in range(1, 19)]
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]        # StimList TrialID, same split as Encoder_NODE and the TSE folders
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
    "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
    "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
    "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ",
    "O2", "CB2",
]


def _mirror(ch):
    if not ch[-1].isdigit():
        return ch
    d = int(ch[-1])
    return ch[:-1] + str(d + 1 if d % 2 else d - 1)


MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]
LEFT_IDX = [i for i, c in enumerate(CHANNELS) if c[-1].isdigit() and int(c[-1]) % 2 == 1]   # 27 left electrodes
RIGHT_IDX = [MIRROR_PERM[i] for i in LEFT_IDX]
MID_IDX = [i for i, c in enumerate(CHANNELS) if not c[-1].isdigit()]                         # 8 midline
FRONTAL_IDX = [CHANNELS.index(c) for c in ("FP1", "FPZ", "FP2", "AF3", "AF4")]   # eye-movement control (no hEOG)

# ================================================================ windows (the 2 s floor)
MIN_WIN_S = 2.0
TRAIN_WINS_S = (2.0, 4.0)       # matching window drawn per step (hop = half a window)
EVAL_WINS_S = (2.0, 4.0, 8.0)
DEC_WIN_S, DEC_HOP_S = 2.0, 0.25   # tracker: a decision every 0.25 s from the last 2 s of matching
MIN_PURITY = 0.8

# ================================================================ model
MODEL_FS = 64                   # all outputs at 64 Hz (= 16 kHz audio with a 250-sample hop)
WARMUP_S = 2.0                  # every crop / trial starts with 2 s of EEG whose outputs are not scored
SUBJECT_ADAPTER = True
TIME_BRANCHES = ("attn", "attn_nopos", "conv")   # conv = Encoder_NODE's front-end (the baseline)
SWITCH_BRANCHES = ("spec", "fs")                 # fs = Encoder_NODE's slow GRU on the fast state (the baseline)
SIDES = ("blind", "aware")      # aware: no mirror / stream-swap augmentation + an attended-ear head (signed lateralization)
EAR_W = 0.5                     # stage-1 weight of the ear head's BCE (side-aware only)

# time branch
D_TOK = 32                      # features per electrode token
N_HEADS = 4                     # spatial attention heads
N_POOL = 8                      # learned queries pooling 62 tokens ("input-dependent spatial filters")
N_FOURIER = 6                   # position encoding: sin/cos of xyz at 2^0 .. 2^5
KNN = 4                         # neighbours of the causal conv position encoding (CBraMod ACPE, on the scalp)
PE_KERNEL = 7                   # its causal temporal kernel at 64 Hz (~0.1 s)
N_VIRTUAL, D_FEAT = 32, 64      # conv baseline: spatial filters, front-end features
K_CTRL = 64                     # input to the fast GRU
D_FAST = 64
EMB_DIM = 64                    # e(t)
DROPOUT = 0.2

# spectral branch
BP_BANDS = [(1, 4), (4, 8), (8, 13), (13, 30)]
BP_TAPS = 97                    # causal FIR band-pass (0.375 s group delay)
BP_AVG_S = 1.0                  # causal power average
SPEC_LAGS_S = (0.5, 1.0, 2.0)   # change features against t - lag
D_SPEC = 16                     # learned projections of lateralization / symmetric power
D_SLOW = 32

# matcher / speech tower / tracker (as Encoder_NODE)
MAX_LAG, LAG_STEP = 32, 2       # EEG lags speech by 0..0.5 s
SCALE_INIT = 10.0
KAPPA_MIN, KAPPA_MAX = 0.2, 5.0
MARGIN_SCALE_INIT = 10.0
TAU0 = 1.0
SWITCH_R_S = 5.0
LAMBDA_SW, LAMBDA_HAZ, LAMBDA_SMOOTH, SMOOTH_BETA = 0.5, 0.5, 0.05, 0.8

# fusion probe: mono mixture log-Mel (Q) x EEG e(t) (K, V) -> attended talker's log-Mel
N_MEL, N_FFT, HOP = 64, 512, 250   # 16 kHz / 250 = 64 Hz: one mixture frame per e(t) frame
D_FUSE = 128
FUSE_WIN_S = 2.0                # each mixture frame attends to the last 2 s of e(t)
FUSE_HEADS = 4

# ================================================================ training
#   0: masked forecasting   1: EEG-speech matching   2: switch branch + tracker   3: fusion probe
OUT_S = {0: 6.0, 1: 8.0, 2: 20.0, 3: 10.0}
BATCH = {0: 32, 1: 32, 2: 16, 3: 16}
LR = {0: 1e-3, 1: 1e-3, 2: 1e-3, 3: 1e-3}
EPOCHS = {0: 15, 1: 80, 2: 30, 3: 30}
STEPS_PER_EPOCH = 200
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
PATIENCE = 10
LR_FACTOR, LR_PATIENCE, LR_MIN = 0.5, 3, 1e-5
SEED = 0

NEG_MIN_GAP_S = 4.0
MIRROR_P = 0.5
ELEC_DROP = 0.1
NOISE_STD = 0.05
PAIR_SWAP_P = 0.5
MASK_CENTRES, MASK_SIZE = 3, 5  # stage 0: zero 3 scalp patches of 5 neighbouring electrodes (~24 %)
FORECAST_H = 8                  # predict the next 0.125 s of 64 Hz EEG (all electrodes, unmasked)
FORECAST_W = {0: 1.0, 1: 0.1, 2: 0.0, 3: 0.0}

# ================================================================ evaluation
SWITCH_TOL_S = 5.0
KEYPRESS_EXCL_S = 2.0           # "far" decisions: no key press within [t - 2 s window - 2 s, t + 2 s]
MIN_SEG_S = 1.0
SI_SDR_CAP = 30.0
EVAL_BATCH = 12
