"""
Configuration / hyperparameters for the AASD attention-switch-detection
Transformer.

Point DATA_ROOT at the folder that directly contains S1/, S2/, ... S18/
(each holding S{n}.mat). StimList.xlsx can live alongside them (unused by
this pipeline directly -- the switch labels come from the events embedded
in each subject's .mat file, not from StimList.xlsx).

Confirmed from S1.mat:
    EEG_new.data  : (62 channels, 7680 samples, 60 trials) float32
                    -> 7680 samples / 60 s trial = 128 Hz
    EEG_new.event : (n_events, 5) object array, columns =
                    [type_code(str), latency(float, continuous samples,
                     1-indexed), urevent(int, ignored), duration(0,
                     ignored), trial_number(int, 1..n_trials)]
    Type codes '11'-'72' = trial/stimulus start (matches StimList Trigger
                            column).
                '179'     = attention switches to LEFT
                '184'     = attention switches to RIGHT
"""

# ---------------- Paths ----------------
DATA_ROOT = "./eeg"                        # folder with S1/S1.mat, S2/S2.mat, ...
SUBJECTS = [f"S{i}" for i in range(1, 19)]  # S1..S18
import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # project root
CHECKPOINT_DIR = os.path.join(_ROOT, "checkpoints", "transfomer_model")
RESULTS_DIR = os.path.join(_ROOT, "results", "transfomer_model")

# ---------------- Signal / windowing ----------------
FS = 128                        # Hz (confirmed: 7680 samples / 60 s trial)
TRIAL_LEN_SAMPLES = 7680        # fallback default; actual value read from data.shape[1]
WINDOW_SEC = 2.0
WINDOW_SAMPLES = int(WINDOW_SEC * FS)   # 256
WINDOW_STRIDE = WINDOW_SAMPLES          # non-overlapping windows; set < WINDOW_SAMPLES for overlap

LEFT_CODE = "179"
RIGHT_CODE = "184"
LABEL_MAP = {LEFT_CODE: 0, RIGHT_CODE: 1}   # 0 = Left, 1 = Right

# ---------------- Split (trial-level, per-subject, then pooled) ----------------
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
TEST_FRAC = 0.1
SPLIT_SEED = 42

# ---------------- Model (per AASD paper) ----------------
D_MODEL = 128        # not specified in paper; must be divisible by N_HEADS
N_HEADS = 8
N_LAYERS = 4
FFN_DIM = 256
DROPOUT = 0.3
N_CLASSES = 2

# ---------------- Training (per AASD paper) ----------------
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 50
DEVICE = "cuda"      # train.py falls back to cpu automatically if unavailable
NUM_WORKERS = 2
