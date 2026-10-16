"""Every setting of the DiffSpEx (conditional score-based diffusion TSE) pipeline.

Scripts are run from src/diffusion/. Paper: Nguyen et al., "Conditional diffusion model for target
speaker extraction" (DiffSpEx, arXiv 2310.04791). Values marked [paper] are taken from Sec. 4.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (contains dataset/, checkpoints/)
AUDIO_DIR = ROOT / "dataset" / "audio"              # mixed_XXX.wav, dichotic stereo, 16 kHz
EEG_DIR = ROOT / "dataset" / "eeg"                  # S<n>/S<n>.mat (only for --schedule eeg)
STIMLIST = ROOT / "dataset" / "StimList.xlsx"       # Trigger -> MixFile / EarCondition

CACHE_DIR = ROOT / "cache" / "diffusion"
SOURCES_NPZ = CACHE_DIR / "sources_8k.npz"          # left / right talker per stimulus at 8 kHz
EMB_NPZ = CACHE_DIR / "ecapa_embeddings.npz"        # ECAPA enrollment embeddings per stimulus/side
CKPT_DIR = ROOT / "checkpoints" / "diffusion"
ECAPA_DIR = CKPT_DIR / "ecapa"                      # speechbrain/spkrec-ecapa-voxceleb download
OUT_DIR = ROOT / "results" / "diffusion"

# ================================================================= data
SUBJECTS = [f"S{i}" for i in range(1, 19)]
N_EEG_CHANNELS = 62
EEG_FS = 128
TRIAL_SAMPLES = 7680                                # 60 s of EEG per trial
LABEL_CODES = {179: 0, 184: 1}                      # attention switch marker -> 0 LEFT, 1 RIGHT
LEADIN_FILL_S = 3.0                                 # first marker this early -> held from t=0
MIN_KNOWN_FRAC = 0.8                                # eeg schedule: window needs >=80% known labels

SRC_SR = 16000                                      # files on disk; ECAPA-TDNN runs at 16 kHz
SR = 8000                                           # [paper] the diffusion model runs at 8 kHz
SIDES = ("left", "right")                           # channel 0 / channel 1 of mixed_XXX.wav

# ================================================================= windows
WIN_S = 2.0                     # analysis window: each window has ONE target talker
WIN = int(WIN_S * SR)           # 16000 samples
MIN_REF_RMS = 1e-3              # metrics skip windows whose target is ~silent
TRAIN_MIN_REF_RMS = 5e-3        # training crops with a ~silent target are redrawn
AUG_REL_GAIN_DB = 5.0           # training: interferer gain drawn from +/- this (0 disables)

# ================================================================= speaker embedding (ECAPA-TDNN)
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
EMB_DIM = 192                   # [paper] e_ts in R^192
ENROLL_S = 4.0                  # enrollment chunk length (clean target talker)
ENROLL_HOP_S = 2.0              # chunks every 2 s -> 29 chunks per 60 s stimulus side
ENROLL_GAP_S = 0.0              # an enrollment chunk must not overlap the window (+ this margin)
# "chunk": one random clean 4 s chunk of the target talker (paper: "random sample of the clean
#          signal"); "mean": mean of every non-overlapping chunk (paper's "60s" variant).
EVAL_ENROLL = "chunk"

# ================================================================= STFT  [paper Sec. 4.4]
N_FFT = 254                     # -> B = 128 frequency bins
HOP = 64
FRAME_MULT = 16                 # frames padded to a multiple of this (U-Net down-sampling)
SPEC_ALPHA = 0.5                # c~ = beta |c|^alpha e^{i angle c}
SPEC_BETA = 0.15

# ================================================================= SDE (OUVE)  [paper]
GAMMA = 2.0                     # stiffness of the mean reversion towards y
SIGMA_MIN = 0.05
SIGMA_MAX = 0.5
T_EPS = 0.03                    # smallest diffusion time used in training and sampling
N_STEPS = 30                    # [paper] reverse steps
SNR = 0.5                       # [paper] r of the annealed-Langevin corrector
CORRECTOR_STEPS = 1

# ================================================================= model (NCSN++-style U-Net)
NF = 128                        # base channels
CH_MULT = (1, 2, 2, 2)          # [paper] 4 encoder / decoder levels
NUM_RES_BLOCKS = 2              # [paper] 2 ResNet blocks per level, no attention
TEMB_DIM = 512                  # [paper] e_t in R^512
FOURIER_SCALE = 16.0
DROPOUT = 0.0

# ================================================================= training  [paper Sec. 4.4]
DEVICE = "cuda"
SEED = 1234
BATCH_SIZE = 4                  # ~1.6 GB of GPU memory per sample (fits next to other jobs)
GRAD_ACCUM = 12                 # effective batch 48  [paper]; with a free 24 GB GPU: 12 x 4
LR = 5e-4                       # [paper] Adam, 5e-4
WARMUP_STEPS = 2000             # [paper] linear warm-up (optimizer steps)
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
AMP = False                     # bf16 autocast (off: diffusion targets are small numbers)
EPOCHS = 150
STEPS_PER_EPOCH = 200           # optimizer steps per epoch (random 2 s crops, no fixed epoch)
NUM_WORKERS = 4
LOG_EVERY = 10                  # optimizer steps between printed log lines
VAL_EVERY = 2                   # epochs between sampled validations
VAL_WINDOWS = 48                # fixed validation windows sampled with the full PC sampler
MONITOR = "val/si_sdr"          # selects best.pt (higher is better)
KEEP_EPOCH_CKPTS = 3

# ================================================================= splits
# By StimList TrialID (same as src/neurocodec), so a stimulus never appears in two splits.
# TrialIDs 1-2 (mix_100 / mix_200) were never presented to subjects but their audio is usable.
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

CHECKPOINT = CKPT_DIR / "best.pt"
