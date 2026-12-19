"""fctside: side-aware FCTNet-style EEG encoder for switch_tse's Option A (mono mixture, side map learned).

One encoder gives the three signals Option A uses, on NODE_V2's 64 Hz grid (so switch_tse/sidemap.py reads its
evidence unchanged): e(t) for the voice matcher, the attended-ear logit, the switch hazard.
Run from this folder:  cd src/fctside ; PY=../../.venv/bin/python
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NODE_CACHE = ROOT / "cache" / "Encoder_NODE"          # READ ONLY: eeg_S<n>.npy (60, 62, 7680), listens.json
MEL_NORM = ROOT / "cache" / "switch_tse" / "v2" / "mel_norm.npz"   # READ ONLY: loudness-normalised 28-band Mel per
                                                                    # talker (row 0 = left), 128 Hz, standardised
CACHE_DIR = ROOT / "cache" / "fctside"
CKPT_DIR = ROOT / "checkpoints" / "fctside"
OUT_DIR = ROOT / "results" / "fctside"

# ================================================================ data (same split and grid as NODE_V2 / switch_tse)
EEG_FS, MODEL_FS = 128, 64
TRIAL_SAMPLES = 7680
N_CH, N_MEL = 62, 28
WARMUP_S = 2.0                                       # outputs of the first 2 s of a crop / trial are never scored
DEC_WIN_S, DEC_HOP_S = 2.0, 0.25                     # matching margin over the last 2 s, a decision every 0.25 s
CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3",
    "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5",
    "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2"]
_mirror = lambda ch: ch if not ch[-1].isdigit() else ch[:-1] + str(int(ch[-1]) + 1 if int(ch[-1]) % 2 else int(ch[-1]) - 1)
MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]
LEFT_IDX = [i for i, c in enumerate(CHANNELS) if c[-1].isdigit() and int(c[-1]) % 2 == 1]   # 27 left electrodes
RIGHT_IDX = [MIRROR_PERM[i] for i in LEFT_IDX]

# ================================================================ encoder (FCTNet-style, causal)
SUB_BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30))    # FCTNet / SAASDNet sub-bands; the 30-50 Hz band is absent
                                                     # from the 0.5-32 Hz EEG cache, so 4 instead of 5
FIR_TAPS = 97                                        # causal FIR band-pass (as NODE_V2's band power)
CA_WIN_S = 1.0                                       # channel attention: variance over the last 1 s (causal)
D_MODEL = 64                                         # e(t) width (= NODE_V2's, for the matcher)
KERNEL = 17                                          # FCTNet's temporal kernel
HEADS = 8
ATTN_WIN_S = 2.0                                     # causal self-attention over the last 2 s of frames
TA_DROPOUT = 0.3                                     # FCTNet uses 0.5 on 1 s windows; lower for long causal crops
D_SLOW = 32                                          # hazard GRU
BP_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30))       # ear head's band powers (as NODE_V2's EarHead)
BP_AVG_S = 1.0
EAR_DROPOUT = 0.2
MAX_LAG, LAG_STEP, SCALE_INIT = 32, 2, 10.0          # matcher: EEG lags speech by 0..0.5 s (as NODE_V2)

# ================================================================ training (NODE_V2's losses, so only the encoder differs)
OUT_S = 16.0                                         # crop length after the warm-up
TRAIN_WINS_S = (2.0, 4.0)                            # matching window per step (hop = half a window)
MIN_PURITY = 0.8
NEG_MIN_GAP_S = 4.0                                  # negatives: both talkers >= 4 s away (InfoNCE, 4 logits)
EAR_W = 0.5                                          # ear BCE weight (NODE_V2's EAR_W)
HAZ_W = 0.5                                          # hazard BCE weight (NODE_V2's LAMBDA_HAZ)
SWITCH_R_S = 5.0                                     # hazard target: triangles of +-5 s around each switch
PAIR_SWAP_P = 0.5                                    # swap the two talker streams (the STREAM label flips, the EAR
                                                     # label does not): the matcher cannot use stream order
ELEC_DROP, NOISE_STD = 0.1, 0.05                     # no hemisphere mirroring: side-aware
BATCH = 16
LR, WEIGHT_DECAY = 1e-3, 1e-4
EPOCHS = 60                                          # upper bound
STEPS_PER_EPOCH = 200
PATIENCE = 10                                        # epochs without a better validation matching accuracy
LR_FACTOR, LR_PATIENCE, LR_MIN = 0.5, 3, 1e-5
GRAD_CLIP = 1.0
SEED = 0
