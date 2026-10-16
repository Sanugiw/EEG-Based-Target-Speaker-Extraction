"""Every setting of the FlowTSE (conditional flow matching TSE on mel spectrograms) pipeline.

Scripts are run from src/flowtse/. Paper: Navon et al., "FlowTSE: Target Speaker Extraction with
Flow Matching" (Interspeech 2025). Values marked [paper] are taken from Secs. 3-4; [F5] marks values
the paper inherits from F5-TTS (its ref. [19]) without restating them.

Data: the mixture is the sum of the two dichotic channels (left + right talker). Which talker is the
target comes from the TRUE attention labels of every listen (subject x EEG trial): the 179 / 184
switch markers, turned into segments as src/saasdnet does (trial_info). Training and evaluation use
2 s windows laid from the first marker; a window's target is the talker the subject attended in it.
The model runs at 24 kHz because the pretrained Vocos vocoder does.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (contains dataset/, checkpoints/)
AUDIO_DIR = ROOT / "dataset" / "audio"              # mixed_XXX.wav, dichotic stereo, 16 kHz
EEG_DIR = ROOT / "dataset" / "eeg"                  # S<n>/S<n>.mat (only the event markers are read)
STIMLIST = ROOT / "dataset" / "StimList.xlsx"       # Trigger -> MixFile / EarCondition

CACHE_DIR = ROOT / "cache" / "flowtse"
SOURCES_NPY = CACHE_DIR / "sources_24k.npy"         # (S, 2, N) left / right talker at 24 kHz (memory-mapped)
META_NPZ = CACHE_DIR / "meta.npz"                   # per-stimulus metadata
EMB_NPZ = CACHE_DIR / "ecapa_embeddings.npz"        # ECAPA embeddings (diagnostics + speaker-similarity metric)
LISTENS_JSON = CACHE_DIR / "listens.json"           # per (subject, EEG trial): stimulus + true attention segments
CKPT_DIR = ROOT / "checkpoints" / "flowtse"
VOCODER_DIR = CKPT_DIR / "phase_vocoder"            # train.py --vocoder output
ECAPA_DIR = CKPT_DIR / "ecapa"                      # speechbrain/spkrec-ecapa-voxceleb download
DNSMOS_DIR = CKPT_DIR / "dnsmos"                    # Microsoft DNSMOS onnx models (paper's OVRL / DNSMOS)
OUT_DIR = ROOT / "results" / "flowtse"

# ================================================================= data
SUBJECTS = [f"S{i}" for i in range(1, 19)]
N_EEG_CHANNELS = 62
EEG_FS = 128
TRIAL_SAMPLES = 7680                                # 60 s of EEG per trial
LABEL_CODES = {179: 0, 184: 1}                      # attention switch marker -> 0 LEFT, 1 RIGHT (= audio channel)
MAX_START_OFFSET = 64                               # EEG samples; a later stimulus trigger is treated as 0 (src/saasdnet)
# As src/saasdnet: a marker holds until the next one (or the trial end); the time before the first
# marker has no label and is not used.

SRC_SR = 16000                                      # files on disk; ECAPA-TDNN runs at 16 kHz
SR = 24000                                          # [paper] model / Vocos sample rate
METRIC_SR = 8000                                    # metrics are computed here (8 kHz = same as src/diffusion)
SIDES = ("left", "right")                           # channel 0 / channel 1 of mixed_XXX.wav

# ================================================================= windows (true attention labels)
WIN_S = 2.0                     # window length; laid from the first attention marker of a listen
WIN = int(WIN_S * SR)           # 48000 samples at 24 kHz
TRAIN_STRIDE_S = 1.0            # training windows start every 1 s (evaluation: every --hop_s, default WIN_S / 2)
TRAIN_MIN_PURITY = 0.8          # training: window label (majority) must cover >= 80 % of it (src/saasdnet)
MIN_REF_RMS = 1e-3              # metrics skip windows whose target is ~silent
TRAIN_MIN_REF_RMS = 5e-3        # training windows with a ~silent target are left out
AUG_REL_GAIN_DB = 0.0           # training: interferer gain drawn from +/- this; 0 = mixture is exactly left + right
TARGET_RMS = 0.1                # [F5] every mixture window (and every enrollment) is scaled to this RMS
MIN_SEG_S = 1.0                 # evaluate.py: attention segments shorter than this are not scored

# ================================================================= enrollment (clean target audio)
# FlowTSE conditions on enrollment AUDIO (its mel), not on an embedding: clean audio of the attended
# talker from the same stimulus that does not overlap the window.
ENROLL_MIN_S = 1.0              # [paper] training: enrollment length ~ U[1, 5] s
ENROLL_MAX_S = 5.0
ENROLL_S = 4.0                  # evaluation: fixed length (src/diffusion's ECAPA chunks are 4 s too)
ENROLL_HOP_S = 2.0              # evaluation candidates start every 2 s -> 29 per 60 s stimulus side
ENROLL_GAP_S = 0.0              # an enrollment must not overlap the window (+ this margin)

# ================================================================= ECAPA (diagnostics / SIM metric only)
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
EMB_DIM = 192

# ================================================================= mel features  [paper Sec. 4.1, = Vocos]
N_MELS = 100                    # [paper] 100-d log mel filterbank, 24 kHz, hop 256
N_FFT = 1024
HOP = 256
MEL_CLAMP = 1e-5                # [F5] log(clamp(mel, 1e-5)): floor -11.5
VOCOS_SOURCE = "charactr/vocos-mel-24khz"

# ================================================================= flow matching  [paper Sec. 3]
NFE = 32                        # [paper] Euler ODE steps at inference
CFG = 2.0                       # [paper] classifier-free guidance strength
SWAY = -1.0                     # [paper, F5] sway sampling coefficient s (t + s (cos(pi t / 2) - 1 + t))
ODE_METHOD = "euler"            # [F5] "euler" or "midpoint"
# CFG training: per sample, drop the enrollment (speaker condition) or all audio conditions.
# The paper does not say which; F5 drops audio with 0.3 and everything with 0.2.
P_DROP_ENROLL = 0.2
P_DROP_ALL = 0.1
CFG_NULL = "enroll"             # null branch at inference: "enroll" (no speaker) or "all" (unconditional)

# ================================================================= model (DiT, F5-TTS style)
# [paper] 22 layers, 16 heads, dim 1024, FFN 2048 (~336 M parameters). That is sized for 460 h of
# LibriSpeech; we have 46 min of training audio, so the default is a reduced model of about the same
# size as src/diffusion's score network. `train.py --size paper` uses the paper's.
MODEL_SIZES = {
    "paper": dict(dim=1024, depth=22, heads=16, ff_mult=2),
    "small": dict(dim=512, depth=12, heads=8, ff_mult=2),
}
MODEL_SIZE = "small"
CONV_POS_KERNEL = 31            # [F5] convolutional position embedding
CONV_POS_GROUPS = 16
DROPOUT = 0.1                   # [F5]
SEGMENT_EMB = True              # learned enrollment / mixture segment embedding (not in the paper)

# ================================================================= training
DEVICE = "cuda"
SEED = 1234
BATCH_SIZE = 16                 # 2 s mixture + 1-5 s enrollment: ~7.5 k frames per step [paper: 11 k]
GRAD_ACCUM = 1
LR = 1e-4                       # [paper] AdamW, peak 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 2000             # linear warm-up, then constant
GRAD_CLIP = 1.0                 # [F5]
EMA_DECAY = 0.999
AMP = True                      # bf16 autocast (the targets are log-mels of order 1-10)
EPOCHS = 12                     # an epoch is one pass over every training window (~2.4 k steps)
NUM_WORKERS = 4
LOG_EVERY = 20
VAL_EVERY = 1                   # epochs between sampled validations
VAL_WINDOWS = 48                # fixed validation windows sampled with the full ODE sampler
MONITOR = "val/mag_si_sdr"      # selects best.pt (higher is better; phase-blind, see metrics.py)
KEEP_EPOCH_CKPTS = 0            # > 0: also keep the last k per-epoch EMA snapshots (0.18 GB each)

# ================================================================= phase-conditioned vocoder  [paper Sec. 3.3]
PV_STEPS = 5000                 # [paper] 5000 training steps
PV_BATCH = 16
PV_LR = 2e-4
PV_WARMUP = 250
PV_VAL_EVERY = 250              # steps between validations
PV_XATTN_HEADS = 8
PV_XATTN_WINDOW = 8             # cross-attention sees mixture frames within +/- this many frames
PV_MIX_LAYERS = 2               # ConvNeXt blocks that encode the mixture STFT features
PV_CHECKPOINT = VOCODER_DIR / "best.pt"

# ================================================================= splits
# By StimList TrialID (as src/diffusion, src/neurocodec), so a stimulus never appears in two splits; every
# subject's listens of a stimulus go to that stimulus's split. TrialIDs 1-2 (mix_100 / mix_200) were never
# presented, so they have no attention labels and no windows.
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

CHECKPOINT = CKPT_DIR / "best.pt"
