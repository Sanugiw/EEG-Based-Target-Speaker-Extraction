"""sage_switch_tse configuration: SAGE's switch-detection mechanism inside switch_tse's stay/switch filter.

Everything this folder writes stays here (cache/, checkpoints/, results/). The AASD_Transformer checkout is READ ONLY:
dataset, the EEG cache and switch_tse's cached NODE_V2 evidence are read, nothing there is imported or changed.
Run from this folder:  PY=/home/sanugi/projects/AASD_Transformer/.venv/bin/python ; PYTHONDONTWRITEBYTECODE=1 $PY train.py
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
AASD = Path(os.environ.get("AASD_ROOT", str(Path(__file__).resolve().parents[2])))
NODE_CACHE = AASD / "cache" / "Encoder_NODE"             # eeg_S<n>.npy (60, 62, 7680) f16 band-passed/z-scored/EA + listens.json
EVIDENCE = AASD / "cache" / "switch_tse" / "v2" / "evidence_node_pretrained.npz"   # NODE_V2 margin + hazard (switch_tse)
AUDIO_DIR = AASD / "dataset" / "audio"
CACHE_DIR, CKPT_DIR, OUT_DIR = HERE / "cache", HERE / "checkpoints", HERE / "results"

# ---- dataset facts / split (identical to switch_tse: stimulus-disjoint, all 18 subjects in every split)
EEG_FS, TRIAL_SAMPLES, N_CH = 128, 7680, 62
SR, METRIC_SR = 16000, 8000
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]
TARGET_DB, ACTIVE_RANGE_DB = -28.0, 40.0                 # loudness normalisation of the talkers (switch_tse v2)
DEC_HOP_S = 0.25                                         # decision step of switch_tse's filter
CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3",
    "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5",
    "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2"]
_mirror = lambda ch: ch if not ch[-1].isdigit() else ch[:-1] + str(int(ch[-1]) + 1 if int(ch[-1]) % 2 else int(ch[-1]) - 1)
MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]

# ---- SAGE EEG blocks (values of src/sage/sage.ipynb unless marked)
FEAT_DIM, GATE_HID = 64, 32
MAX_SHIFT = 32                                           # latency alignment: shifts 0..32 samples (0.25 s), CAUSAL  # DEVIATION: paper +-D
DROPOUT = 0.15                                           # notebook 0.10; a little more because the detector is the only trained part
TAU0, LAMBDA_T = 1.0, 1.0                                # soft gate temperature  tau = tau0 + lambda * p_sw (Eq. 3)
POOL = 8                                                 # 128 Hz -> 16 Hz before the temporal model   # DEVIATION (added)
TCN_DIL = (1, 2, 4, 8, 16, 32)                           # causal temporal model, receptive field ~8 s  # DEVIATION: paper k=3 conv
TCN_K = 3
GAMMA_TV, GAMMA_UNC, BETA_SW = 0.05, 0.05, 0.8           # L_tv-sw, L_smooth, beta (Eq. 8-9, notebook values)
MC_TRAIN, MC_EVAL = 3, 20                                # dropout passes (training regulariser / inference uncertainty)

# ---- switch target (side-agnostic: "a switch happened", never "which ear")
SW_LAG_S = 1.0                                           # target bump sits this long AFTER the switch (neural latency)
SW_SIGMA_S = 0.5
POS_WEIGHT = 8.0

# ---- training (SAGE's tri-stage recipe adapted: separator is switch_tse's generator, so stage 1 = EEG detector)
CROP_S = 24.0
BATCH, LR, WD = 32, 1e-3, 1e-2
EPOCHS, STEPS, PATIENCE = 60, 60, 10
LR_FT = 1e-4                                             # stage 3 (end-to-end through the filter)
AUG_MIRROR_P, AUG_CHDROP, AUG_NOISE = 0.5, 0.1, 0.05
SEED = 0

# ---- stay/switch filter (switch_tse.switch.StaySwitchFilter + uncertainty term)
MAX_AGE_S = 40.0
FIT_STEPS, FIT_LR = 400, 0.05
H0_REG, SMOOTH_REG = 1e-2, 1e-1
COMMIT_GRID = (0.5, 0.6, 0.7, 0.8)
REFRACTORY_GRID_S = (0.0, 1.0, 2.0)
GAMMA_GRID = (0.0, 0.5, 1.0, 2.0)
SWITCH_TOL_S, MIN_SEG_S, SI_SDR_CAP = 5.0, 1.0, 30.0

# ---- linear envelope decoder (matcher.py): the 'which talker' evidence, fitted on the TRAIN stimuli only
LM_FS = 32                                               # decoder rate (EEG band-passed 1-8 Hz, envelope low-passed)
LM_BAND = (0.5, 4.0)
LM_LAG_S = 0.5                                           # EEG 0..0.5 s after the speech
LM_ENV_POWER = 0.6
LM_LAMBDAS = (1e1, 1e3, 1e5, 1e6, 1e7)
LM_WINDOWS_S = (2.0, 8.0, 20.0)

# ---- SAGE's alpha (left/right bias) head: lateralisation-based, reported SEPARATELY (confound; see README)
EAR_W = 0.5
