"""
Configuration for the SGAD implementation (Ding et al., "SGAD: A State-Guided Adaptive Decision Framework for
Robust EEG-Based Auditory Attention Switch Decoding", 2026) on the left/right AASD dataset.

SGAD reuses the cache written by ../saasdnet/prepare_data.py (5 band-passed sub-bands at 128 Hz per subject,
per-stimulus left/right speech features, switch segments). Paths default to the project root, so it can be run from any directory:
    python src/sgad/train_sgad.py
"""

import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # project root
CACHE_DIR = os.path.join(ROOT, "cache")
STIM_LIST = os.path.join(ROOT, "dataset", "StimList.xlsx")
RESULTS_DIR = os.path.join(ROOT, "results", "sgad")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints", "sgad")

# ---------------- Speech features ----------------
# Default: 28-band Mel spectrogram per ear at 128 Hz (cache/audio_feats.npz, written by ../saasdnet/prepare_data.py;
# the FCTNet paper's Mel setting). On AASD it beats the wav2vec features by ~3 points (LOAO fold 0, SGAD 62.9 vs
# 59.7 %). The paper's wav2vec 2.0 layer 14 -> PCA 64 -> 128 Hz features: SPEECH_FILE_W2V (--speech_file).
SPEECH_FILE = os.path.join(ROOT, "cache", "audio_feats.npz")
W2V_MODEL = "facebook/wav2vec2-large-xlsr-53"     # checkpoint not specified in the paper
W2V_LAYER = 14
SPEECH_DIM = 64
SPEECH_FILE_W2V = os.path.join(ROOT, "cache", "sgad", "speech_w2v.npz")   # written by extract_w2v.py
SUBJECTS = [f"S{i}" for i in range(1, 19)]
FS = 128

# ---------------- Windowing (paper Sec. 3.1: 1.0 s windows, 0.2 s step) ----------------
WINDOW_SEC = 1.0
STEP_SEC = 0.2

def run_tag(speech_file, window_sec):
    """Part of the default run name: speech features ('mel' / 'w2v') + window if not the paper's 1 s ('_w2s')."""
    tag = "w2v" if "w2v" in os.path.basename(speech_file) else "mel"
    return tag if abs(window_sec - 1.0) < 1e-9 else f"{tag}_w{window_sec:g}s"


# ---------------- Encoders ----------------
D_MODEL = 64                 # d = 64

# ---------------- Stage 1: encoder pretraining (paper Sec. 3.3) ----------------
ENC_LR = 1e-3
ENC_BATCH = 64
ENC_EPOCHS = 50
WEIGHT_DECAY = 1e-4          # SGAD layer
ENC_WEIGHT_DECAY = 0.01      # encoders: FCTNet paper value; with 1e-4 the scale-invariant Pearson loss lets
                             # FCTNet's activations grow until the attention backward overflows (NaN)
PAIR_SWAP_P = 0.5            # pair-swap augmentation
PATIENCE = 10

# ---------------- Stage 2: SGAD ----------------
SGAD_LR = 1e-3
SGAD_BATCH = 64              # "identical optimization settings" as the encoders (batch 64, here = streams)
SGAD_EPOCHS = 50
D_K = 16                     # per-head key/query dim
G_MIN, G_MAX = 0.05, 0.95
LAMBDA_STATE = 0.5
LAMBDA_SMOOTH = 0.05
STATE_R_SEC = 5.0            # triangular soft-label radius R
BURN_IN = 2                  # two-window burn-in (no loss)

# ---------------- SGAD window: validation grid search (paper Sec. 3.3) ----------------
SGAD_W_GRID = [5, 10, 15, 20, 25]

# ---------------- Metrics ----------------
SWITCH_TOL_SEC = 5.0         # tolerance window for a matched switch

# ---------------- Splits ----------------
SPLIT_SEED = 42
N_AUDIO_FOLDS = 3
N_VAL_TRIALS = 5             # "five trials per subject are reserved for validation"
