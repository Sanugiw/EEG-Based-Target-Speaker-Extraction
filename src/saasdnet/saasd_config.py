"""
Configuration for the SAASDNet implementation on the AASD (left/right switch) dataset.

Everything lives in one flat folder; run the scripts from inside it:
    python prepare_data.py --eeg_root ../eeg --audio_root ../dataset/audio
    python train_saasdnet.py
"""

# ---------------- Paths (override on the command line) ----------------
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # project root
EEG_ROOT = "./eeg"                         # contains S1/S1.mat ... S18/S18.mat and StimList.xlsx
AUDIO_ROOT = "./dataset/audio"             # contains mixed_001.wav ... (stereo: ch0 = left ear, ch1 = right ear)
CACHE_DIR = os.path.join(ROOT, "cache")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints", "saasdnet")     # all outputs: <ROOT>/{results,checkpoints}/saasdnet
RESULTS_DIR = os.path.join(ROOT, "results", "saasdnet")
SUBJECTS = [f"S{i}" for i in range(1, 19)]

# ---------------- Events ----------------
LEFT_CODE = "179"                          # attention switches to LEFT
RIGHT_CODE = "184"                         # attention switches to RIGHT
LABEL_MAP = {LEFT_CODE: 0, RIGHT_CODE: 1}  # 0 = left stream (audio ch0), 1 = right stream (audio ch1)

# ---------------- EEG ----------------
FS = 128
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50)]   # delta, theta, alpha, beta, low-gamma
MAX_START_OFFSET = 64                      # samples; larger trigger offsets are treated as 0 (sanity guard)

# ---------------- Speech features ----------------
SPEECH_FEATURE = "w2v"                     # "w2v" or "mel"
W2V_MODEL = "facebook/wav2vec2-large-xlsr-53"
W2V_LAYER = 14
SPEECH_PCA_DIM = 64
N_MELS = 28
MEL_FMIN, MEL_FMAX = 50.0, 5000.0

# ---------------- Windowing / streaming ----------------
WINDOW_SEC = 1.0
OVERLAP = 0.2                              # 20 % overlap, as in the paper
CHUNK_LEN = 8                              # K : windows unrolled per training step (TBPTT)
WARMUP = 2                                 # W : first windows of a mid-trial chunk excluded from the loss

# ---------------- Split (by stimulus, shared across subjects, 8:1:1) ----------------
# Explicit trial-level split, fixed by stimulus (trigger code) and identical for every subject (paper Sec. 3.3).
# 60 stimuli -> 48 / 6 / 6. Every subject's trials of a stimulus go to that stimulus's split:
#   train 864 trials (61,583 windows at 1 s), val 124 trials (8,834), test 92 trials (6,555).
# (Stimuli were played in 14 or 22 trials each across the 18 subjects, hence the uneven trial counts.)
# These are the lists the seeded shuffle below produced (SPLIT_SEED = 42); set SPLIT = None to re-draw.
SPLIT = {
    "train": ["11", "13", "14", "15", "16", "20", "21", "22", "23", "24", "27", "29", "30", "31", "32", "33",
              "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49",
              "50", "52", "53", "55", "56", "57", "59", "60", "61", "63", "64", "65", "66", "68", "69", "70"],
    "val": ["17", "19", "25", "54", "62", "67"],
    "test": ["12", "18", "26", "28", "51", "58"],
}
TRAIN_FRAC = 0.8                           # used only when SPLIT is None
VAL_FRAC = 0.1
SPLIT_SEED = 42

# ---------------- Model ----------------
D_MODEL = 64
N_HEADS = 4
TEMP_LAYERS = 2                            # TempTF^(2)
DROPOUT = 0.2
SAG_HIDDEN = 64
GATE_INIT = 0.7                            # sigma(beta) = 0.7

# ---------------- Training ----------------
BATCH_SIZE = 32                            # chunks per step  (each chunk = CHUNK_LEN windows)
EVAL_BATCH_SIZE = 8                        # whole trial streams per eval step
LR = 1e-3
WEIGHT_DECAY = 1e-3
EPOCHS = 60
LAMBDA_SPK = 0.5
PAIR_SCALE = 10.0                          # multiplies Pearson correlations before CE (correlations are in [-1,1])
GRAD_CLIP = 5.0
ES_PATIENCE = 10
NUM_WORKERS = 2
