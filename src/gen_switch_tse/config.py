"""gen_switch_tse configuration: generative EEG-guided TSE with attention switching.

Spec: "Generative EEG-guided target speaker extraction with attention switching" (architecture specification,
December 2026). Front-end separator -> frozen SSL encoder -> EEG (NODE_V2 encoder) x candidate cross-attention ->
switch head -> soft gate -> gated conditioning C(t) -> semantic tokens -> flow matching on DAC latents -> DAC.

Run everything from this folder:  cd src/gen_switch_tse ; PY=../../.venv/bin/python
"""
import os
from pathlib import Path

# ================================================================ paths
ROOT = Path(__file__).resolve().parents[2]
NODE_DIR = ROOT / "src" / "NODE_V2"                  # the EEG encoder of this code base (imported from its folder)
NODE_CKPT = ROOT / "checkpoints" / "NODE_V2"
NODE_CACHE = ROOT / "cache" / "Encoder_NODE"         # READ ONLY: eeg_S<n>.npy (60, 62, 7680) + listens.json (split)
AUDIO_DIR = ROOT / "dataset" / "audio"               # mixed_NNN.wav: ch0 = left talker, ch1 = right talker
CACHE_DIR = ROOT / "cache" / "gen_switch_tse"        # kmeans.npy, latent_stats.npz (a few MB)
CKPT_DIR = Path(os.environ.get("GST_CKPT_DIR", ROOT / "checkpoints" / "gen_switch_tse"))   # stage<k>_{best,last}.pt
OUT_DIR = Path(os.environ.get("GST_OUT_DIR", ROOT / "results" / "gen_switch_tse"))
EXTRA_SPEECH_GLOB = None                             # e.g. "/data/aishell/wav/train/**/*.wav": more talkers for
                                                     # stages 0-1 (the spec's "large corpus"); None = AASD only

# ================================================================ dataset facts
EEG_FS = 128
TRIAL_SAMPLES = 7680                                 # 60 s of EEG
SR = 16000
TRIAL_WAV = 60 * SR
METRIC_SR = 8000
N_CH = 62
N_SUBJECTS = 18
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]         # StimList TrialID (same split as NODE_V2 / switch_tse / flowtse)
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

# ================================================================ shared frame grid: 50 Hz (SSL = DAC = 320 samples)
FS = 50
HOP = 320

# ================================================================ Stage 0: front-end separator (Conv-TasNet, PIT)
SEP_N, SEP_L = 256, 32                               # encoder filters, window (stride L / 2 = 1 ms)
SEP_B, SEP_H, SEP_P, SEP_X, SEP_R = 128, 256, 3, 8, 3
SEP_CROP_S = 4.0
SEP_BATCH, SEP_LR, SEP_EPOCHS, SEP_STEPS = 8, 1e-3, 60, 500

# ================================================================ frozen SSL encoder
SSL_NAME = "facebook/wav2vec2-large-xlsr-53"         # multilingual (the spec's suggestion for Mandarin); already cached.
SSL_MAX_S = 60.0                                     # audio per SSL micro-batch (GPU memory; output unchanged)
SSL_DIM = 1024                                       # "microsoft/wavlm-large" also works (WavLMModel), 1.2 GB download
SSL_LAYERS = 25                                      # CNN output + 24 transformer layers
TOKEN_LAYER = 12                                     # k-means tokens from this layer (GenTSE: WavLM layer 6)
N_CLUSTERS = 500
KMEANS_FRAMES = 200_000                              # frames used to fit the tokenizer (train stimuli only)

# ================================================================ codec (acoustic representation)
LATENT_DIM = 1024                                    # DAC 16 kHz continuous latent, 50 Hz
N_QUANTIZERS = 9

# ================================================================ EEG branch (Stage 2)
NODE_RUN, NODE_STAGE = "conv_s0_fs", 2               # NODE_V2 checkpoint used to initialise the encoder
NODE_FS = 64                                         # NODE_V2 output rate; resampled to FS = 50
EEG_WARMUP_S = 2.0                                   # EEG before each crop (NODE_V2 scores nothing in its first 2 s)
ALIGN_AT = "eeg"                                     # "eeg": soft shift of the raw EEG before the encoder (spec);
                                                     # "feat": on the 50 Hz encoder features (the cheaper alternative)
ALIGN_D_S = 1.0                                      # shifts in [-D, +D] (offline: +D reads up to 1 s of future EEG)
ALIGN_STEP_EEG = 4                                   # shift grid: 4 samples at 128 Hz (31 ms) -> 65 shifts
ALIGN_STEP_FEAT = 2                                  # 2 frames at 50 Hz (40 ms) -> 51 shifts
D_ATT, ATT_HEADS = 128, 4
ATT_BACK_S, ATT_FWD_S = 2.0, 0.5                     # EEG frame t attends to candidate frames [t - 2 s, t + 0.5 s]
D_HEAD = 64                                          # causal GRU of the switch head
DROPOUT = 0.2                                        # also the MC-dropout rate of the EEG branch
TAU0, LAMBDA_TAU = 1.0, 2.0                          # tau(t) = tau0 + lambda p_sw(t) (both learnable, init here)
SMOOTH_SIGMA_S = 0.3                                 # learnable width of the smoothing kernel at switch peaks
SMOOTH_MAX_S = 1.0                                   # kernel support +-1 s
PEAK_THR, PEAK_RADIUS_S = 0.5, 0.5                   # a switch peak: p_sw local maximum over +-0.5 s and > 0.5
MC_K = 4                                             # MC-dropout passes (training: for u(t); evaluation: reported)
SWITCH_R_S = 2.0                                     # p_sw target: triangle of +-2 s around each marked switch

# ================================================================ generators (Stage 1, frozen afterwards)
GEN_WIN_S = 4.0                                      # generator window: 200 frames
D_GEN, GEN_HEADS = 512, 8
SEM_ENC_LAYERS, SEM_DEC_LAYERS = 2, 6
SEM_MODE = "ar"                                      # "ar": autoregressive decoder; "nar": one parallel pass
AC_BLOCKS = 8
GEN_DROPOUT = 0.1
TOKEN_MASK_P, TOKEN_CORRUPT_P = 0.15, 0.1            # token input dropout / random substitution (exposure bias)
FLOW_STEPS = 16                                      # Euler steps at inference
SEM_TEMP, SEM_TOPK = 0.7, 20
COND_SEP_P = 0.7                                     # Stage 1: C from the separator output (else the clean target)
COND_SWITCH_P = 0.3                                  # Stage 1: simulate a switch (target + gate ramp) inside the window
COND_GATE_NOISE = 0.15                               # Stage 1: |N(0, .)| leaked from the other candidate
GAIN_DB = 2.5                                        # remix: interferer gain uniform in +-2.5 dB around 0 dB
GEN_BATCH, GEN_LR, GEN_EPOCHS, GEN_STEPS = 16, 2e-4, 100, 500

# ================================================================ Stage 2 / 3
CROP_S = 12.0                                        # EEG-branch crop; the generator losses use one 4 s sub-window
EEG_BATCH, EEG_LR, EEG_EPOCHS, EEG_STEPS = 8, 5e-4, 40, 300
ENC_LR_MULT = 0.1                                    # NODE_V2 encoder starts trained: smaller learning rate
JOINT_LR, JOINT_EPOCHS, JOINT_STEPS = 2e-5, 10, 300
GAMMA = dict(aad=1.0, tv=0.05, smooth=0.05, sem=0.2, flow=0.2, sw=0.5)       # stage 2 (sw: p_sw BCE, an addition)
GAMMA_JOINT = dict(aad=1.0, tv=0.05, smooth=0.05, sem=0.05, flow=0.05, sw=0.5)
BETA_TV = 0.8                                        # L_tv-sw = sum (1 - beta p_sw) |g(t) - g(t-1)|
SMOOTH_WIN_S = 0.5                                   # R(g): squared deviation from its +-0.5 s moving average

# ================================================================ common training
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
WARMUP_STEPS = 500
PATIENCE = 8
N_VAL = 64                                           # validation crops per epoch
SEED = 0

# ================================================================ evaluation
EVAL_HOP_S = 2.0                                     # generator windows every 2 s, latent overlap-add
SWITCH_TOL_S = 5.0
NEAR_SWITCH_S = 2.0                                  # "around switches" = within +-2 s of a marker
MIN_SEG_S = 1.0
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"   # speaker similarity (cached)
