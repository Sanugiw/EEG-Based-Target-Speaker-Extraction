"""SAGE (Wang et al. 2026, arXiv:2608.01623) as a reference: Conv-TasNet separator (two fixed-order streams,
s1 = left-ear talker, s2 = right-ear talker) + the EEG switch-aware soft gate, trained in the paper's three
stages on the paper's split (per subject, trials 8:1:1 at random). Run from src/sage_tse."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EEG_DIR = ROOT / "dataset" / "eeg"
AUDIO_DIR = ROOT / "dataset" / "audio"
STIMLIST = ROOT / "dataset" / "StimList.xlsx"
NORMALIZE_RMS = os.environ.get("SAGE_TSE_NORMALIZE_RMS") == "1"
STIM_SPLIT = os.environ.get("SAGE_TSE_SPLIT") == "stim"   # switch_tse's stimulus-disjoint split (all subjects) instead of 8:1:1 per subject
RUN_SUBDIR = "/".join(x for x in ("stim_disjoint" if STIM_SPLIT else "", "rms_normalized" if NORMALIZE_RMS else "") if x)
VAL_TRIAL_IDS = [3, 11, 19, 27, 35, 43, 51, 59]            # StimList TrialID, as the TSE folders
TEST_TRIAL_IDS = [7, 15, 23, 31, 39, 47, 55, 61]
CACHE_DIR = ROOT / "cache" / "sage_tse" / RUN_SUBDIR
CKPT_DIR = ROOT / "checkpoints" / "sage_tse" / RUN_SUBDIR
RESULTS_DIR = ROOT / "results" / "sage_tse" / RUN_SUBDIR

# ---------------------------------------------------------------- data
SUBJECTS = [f"S{i}" for i in range(1, 19)]
EEG_FS = 128
N_EEG_CH = 62
TRIAL_SAMPLES = 7680                       # 60 s
SR = 8000                                  # audio rate (paper: not stated; Conv-TasNet's usual 8 kHz)
LABEL_CODES = {179: 1.0, 184: 0.0}         # gate target: 1 = left ear (stream s1), 0 = right ear (s2)
DEBOUNCE_S = 0.5                           # repeated same-side marker within this time is dropped
SEED = 42
SPLIT = (0.8, 0.1, 0.1)                    # paper: "each participant's dataset split 8:1:1" (random trials)

WIN_S = 4.0                                # training / validation window (EEG 512, audio 32000 samples)
HOP_S = 2.0
MIN_VALID = 0.5                            # window kept if >= this fraction lies after the first marker
SWITCH_HALF_S = 0.5                        # switch target: +-0.5 s around a side change

# ---------------------------------------------------------------- Conv-TasNet (Luo & Mesgarani 2019, best config)
N_FILT, L_FILT = 512, 16                   # encoder filters, filter length (stride 8)
B_CH, H_CH, SC_CH = 128, 512, 128          # bottleneck, block hidden, skip channels
P_KER, X_BLK, R_REP = 3, 8, 3              # kernel, blocks per repeat, repeats
N_SRC = 2

# ---------------------------------------------------------------- EEG gate (paper Sec. 2.2-2.3; sizes from src/sage/sage.ipynb)
FEAT_DIM = 64
GATE_HID = 32
MAX_SHIFT = 32                             # latency alignment window D (samples, +-0.25 s)
DIFF_RADIUS = 32                           # local diffusion kernel radius
PEAK_TH = 0.5                              # switch centres t0: peaks of p_sw above this
SIGMA_MIN, SIGMA_MAX = 1.0, 16.0           # learnable diffusion width range (samples)
TAU0, LAMBDA_T = 1.0, 1.0                  # tau(t) = tau0 + lambda * p_sw(t)
DROPOUT = 0.1
MC_TRAIN, MC_EVAL = 5, 20                  # Monte Carlo dropout passes for the uncertainty u(t)

# ---------------------------------------------------------------- loss (Eq. 9) + aux
GAMMA_TV = 0.05                            # gamma_1 * L_tv-sw
GAMMA_U = 0.05                             # gamma_2 * L_smooth
BETA_SW = 0.8                              # beta in L_tv-sw
SWITCH_W = 1.0                             # aux BCE on p_sw vs switch labels (not in Eq. 9; see README)
SWITCH_POS_W = 5.0

# ---------------------------------------------------------------- training (paper: Adam, lr 1e-4, batch 16)
BATCH = 16
MICRO = 8                                  # gradient accumulation: BATCH / MICRO micro-batches (GPU is shared)
LR = 1e-4
LR_STAGE3 = 1e-5                           # "end-to-end fine-tuning with a smaller learning rate"
WEIGHT_DECAY = 0.0
GRAD_CLIP = 5.0
STAGE1_EPOCHS, STAGE1_STEPS = 120, 500     # separator: random 4 s crops, 500 steps of 16 per epoch
STAGE2_EPOCHS, STAGE3_EPOCHS = 25, 10      # one epoch = every training window once
PATIENCE = {1: 15, 2: 6, 3: 4}             # early stopping on validation SI-SDR
FREEZE_STAGE2 = "all_but_last_repeat"      # "partially freeze the separator": train last TCN repeat + mask head
NUM_WORKERS = 2
