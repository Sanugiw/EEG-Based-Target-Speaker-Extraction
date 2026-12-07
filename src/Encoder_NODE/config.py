"""Encoder_NODE configuration: conv front-end + two-speed neural CDE EEG encoder, trained by EEG-speech
matching and evaluated without a TSE pipeline (clean talker streams stand in for a perfect separator).

Run everything from this folder:  cd src/Encoder_NODE ; PY=../../.venv/bin/python
"""
from pathlib import Path

# ================================================================ paths
ROOT = Path(__file__).resolve().parents[2]
EEG_DIR = ROOT / "dataset" / "eeg"                  # S<n>/S<n>.mat
AUDIO_DIR = ROOT / "dataset" / "audio"              # mixed_NNN.wav, dichotic: ch0 = left talker, ch1 = right
STIMLIST = ROOT / "dataset" / "StimList.xlsx"
SHARED_MEL = ROOT / "cache" / "audio_feats.npz"     # 28-band log-Mel per ear at 128 Hz (src/saasdnet/prepare_data.py)
CACHE_DIR = ROOT / "cache" / "Encoder_NODE"         # eeg_S<n>.npy, listens.json, env_feats.npz
CKPT_DIR = ROOT / "checkpoints" / "Encoder_NODE"    # <core>/stage<k>_{last,best}.pt
OUT_DIR = ROOT / "results" / "Encoder_NODE"

# ================================================================ dataset facts
EEG_FS = 128
TRIAL_SAMPLES = 7680                                # 60 s per trial
N_CH = 62
SR = 16000                                          # wav files
METRIC_SR = 8000                                    # oracle-TSE metrics (same as the TSE folders)
LABEL_CODES = {179: 0, 184: 1}                      # attended ear from this marker on: 0 = left/ch0, 1 = right/ch1
SUBJECTS = [f"S{i}" for i in range(1, 19)]

# split by StimList TrialID (identical to the TSE folders, so encoder and TSE share a test set)
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

# channel order of EEG_new.data (copied from src/Encoder/analyze_reve_embeddings.py)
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
    """P7 -> P8, P8 -> P7; midline channels (...Z) map to themselves."""
    if not ch[-1].isdigit():
        return ch
    d = int(ch[-1])
    return ch[:-1] + str(d + 1 if d % 2 else d - 1)


MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]   # x[:, MIRROR_PERM] swaps the hemispheres

# ================================================================ preprocessing / speech features
BANDPASS = (0.5, 32.0)                              # Hz, applied on top of the released 0.1-45 Hz data
CLIP = 10.0                                         # clip whitened EEG at +/- CLIP (artifact guard)
SPEECH = "mel"                                      # "mel" (shared cache) or "env" (python data.py --speech env)
ENV_BANDS, ENV_FMIN, ENV_FMAX, ENV_POWER = 8, 100.0, 4000.0, 0.6

# ================================================================ model
CORE = "cde"                    # "cde" (neural CDE, the proposal), "gru" or "none" (conv only) for ablations
MODEL_FS = 64                   # front-end output / solver grid (Hz)
INIT_S = 2.0                    # first INIT_S seconds of a window build the initial state (ODEBrain stage 1)
SUBJECT_ADAPTER = True          # per-subject 62x62 mixing, identity init
N_VIRTUAL = 32                  # learned spatial filters
D_FEAT = 64                     # conv front-end features
K_CTRL = 32                     # control-path channels driving the CDE
D_FAST = 64                     # fast (speech-tracking) state
D_SLOW = 32                     # slow (attention-context) state
D_ZG, D_ZS, D_NODE = 48, 16, 32 # graph part / stochastic temporal part of z0, GRU size per electrode
D_HID = 128                     # hidden width of the vector-field MLPs
EPS_SLOW = 0.05                 # slow state evolves ~20x slower than the fast one
LAMBDA_MIN = 4.0                # minimum decay of the fast state (1/s): memory <= ~0.25 s
ODE_METHOD = "rk4"              # "rk4", "midpoint" or "euler" (fixed step = 1 / MODEL_FS)
ZS_NOISE = 0.1                  # ODEBrain's controlled stochasticity on z_s (training only)
DROPOUT = 0.2
BP_WIN = 64                     # band-power windows of the initial-state graph: 0.5 s, hop 0.25 s
BP_BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]

EMB_DIM = 64                    # shared EEG / speech embedding space
MAX_LAG = 32                    # EEG lags speech by 0..MAX_LAG samples at MODEL_FS (0-0.5 s), soft-weighted
LAG_STEP = 2
SCALE_INIT = 10.0               # InfoNCE logit scale on Pearson scores (learnable, clamped to [1, 100])

# tracker (attention decision on top of the matching margin)
DEC_WIN_S, DEC_HOP_S = 1.0, 0.25
KAPPA_MIN, KAPPA_MAX = 0.2, 5.0 # how fast the belief may follow the evidence (1/s)
MARGIN_SCALE_INIT = 10.0
TAU0 = 1.0

# ================================================================ training (indexed by stage)
#   0: self-supervised forecasting   1: EEG-speech matching   2: tracker (encoder frozen)   3: joint fine-tune
OUT_S = {0: 6.0, 1: 6.0, 2: 20.0, 3: 12.0}          # output seconds per crop (+ INIT_S of EEG before it)
BATCH = {0: 32, 1: 32, 2: 16, 3: 16}
LR = {0: 1e-3, 1: 1e-3, 2: 1e-3, 3: 1e-4}
EPOCHS = {0: 15, 1: 80, 2: 30, 3: 40}               # upper bounds; early stopping ends most stages sooner
STEPS_PER_EPOCH = 200
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
PATIENCE = 10                   # epochs without a better val metric before stopping
LR_FACTOR, LR_PATIENCE, LR_MIN = 0.5, 3, 1e-5        # ReduceLROnPlateau on the val metric
SEED = 0

TRAIN_WINS_S = (1.0, 2.0, 4.0)  # matching window drawn per step (hop = half a window)
MIN_PURITY = 0.8                # windows whose label is less pure than this are ignored
NEG_MIN_GAP_S = 4.0             # mismatched negatives: same stimulus, at least this far away
MIRROR_P = 0.5                  # hemisphere swap
ELEC_DROP = 0.1                 # fraction of electrodes zeroed
NOISE_STD = 0.05
PAIR_SWAP_P = 0.5               # random stream order

FORECAST_H = 8                  # predict the next 8 samples (0.125 s) of 64 Hz EEG
FORECAST_W = {0: 1.0, 1: 0.1, 2: 0.0, 3: 0.1}

SWITCH_R_S = 5.0                # triangular switch labels, half-width (SGAD)
LAMBDA_SW, LAMBDA_SMOOTH, SMOOTH_BETA = 0.5, 0.05, 0.8

# ================================================================ evaluation
EVAL_WINS_S = (0.5, 1.0, 2.0, 4.0)
SWITCH_TOL_S = 5.0              # a predicted switch within 5 s after a key press counts (SGAD)
MIN_SEG_S = 1.0                 # oracle-TSE SI-SDR per attention segment of at least this length
SI_SDR_CAP = 30.0               # clean streams make a correct gate exact (SI-SDR -> +inf): clip per segment to +/- cap
EVAL_BATCH = 24
