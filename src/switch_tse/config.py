"""switch_tse configuration: EEG-guided generative TSE with the switching module inside the TSE block.

Design: Docs/TSE_switching_module.pdf (built by report/make_report.py). Run everything from this folder:  cd src/switch_tse ; PY=../../.venv/bin/python
"""
import os
from pathlib import Path

# Waveform loudness ablation. Keep its derived data and results in a separate run directory.
NORMALIZE = os.environ.get("SWITCH_TSE_NORMALIZE", "1") != "0"

# ================================================================ paths
ROOT = Path(__file__).resolve().parents[2]
NODE_CKPT = ROOT / "checkpoints" / "NODE_V2"         # trained NODE_V2 weights, loaded into eeg.py (src/NODE_V2 unused)
SGAD_DIR = ROOT / "src" / "sgad"                     # reference only (switch.py --evidence sgad); not in the loop
SHARED_MEL = ROOT / "cache" / "audio_feats.npz"      # SGAD's speech input: 28-band log-Mel per ear, 128 Hz, standardised
NODE_CACHE = ROOT / "cache" / "Encoder_NODE"         # READ ONLY: EEG + listens.json (the split every folder shares)
AUDIO_DIR = ROOT / "dataset" / "audio"               # mixed_NNN.wav: ch0 = left talker, ch1 = right talker
STIMLIST = ROOT / "dataset" / "StimList.xlsx"
VERSION = "v2" if NORMALIZE else "v2_no_loudness"
CACHE_DIR = ROOT / "cache" / "switch_tse" / VERSION
CKPT_DIR = ROOT / "checkpoints" / "switch_tse" / VERSION
OUT_DIR = ROOT / "results" / "switch_tse" / VERSION

# ================================================================ dataset facts
EEG_FS = 128
TRIAL_SAMPLES = 7680
SR = 16000
METRIC_SR = 8000
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]         # StimList TrialID (same split as NODE_V2 and the TSE folders)
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]

# ================================================================ loudness (v2)
TARGET_DB = -28.0                                    # so loudness cannot steer the decisions (the released files are
ACTIVE_RANGE_DB = 40.0                               # up to 7 dB unbalanced); active = 20 ms frames within 40 dB of the max

# ================================================================ EEG side (NODE_V2: the one EEG encoder)
NODE_RUN = "conv_s0_fs"                              # stage-2 run: matcher + slow branch + hazard trained
NODE_STAGE = 2
MODEL_FS = 64                                        # e(t), h(t) frame rate
WARMUP_S = 2.0                                       # NODE_V2 scores nothing in the first 2 s of a trial
DEC_WIN_S, DEC_HOP_S = 2.0, 0.25                     # matching margin over the last 2 s, a step every 0.25 s
SGAD_RUN = "fctnet_loao_mel"                         # checkpoints/sgad/<run>_fold<k>_encoders.pt

# the EEG encoder's architecture (eeg.py, copied from NODE_V2's config for the "conv" + "fs" run)
N_CH = 62
N_VIRTUAL, D_FEAT, K_CTRL = 32, 64, 64
D_FAST, D_SLOW, EEG_EMB = 64, 32, 64
EEG_DROPOUT = 0.2
MAX_LAG, LAG_STEP, SCALE_INIT = 32, 2, 10.0              # matcher: EEG lags speech by 0..0.5 s
CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3",
    "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5",
    "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2"]
_mirror = lambda ch: ch if not ch[-1].isdigit() else ch[:-1] + str(int(ch[-1]) + 1 if int(ch[-1]) % 2 else int(ch[-1]) - 1)
MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]
MIRROR_P, ELEC_DROP, NOISE_STD = 0.5, 0.1, 0.05          # Stage-1 EEG augmentation (as NODE_V2's side-blind training)

# ================================================================ Option A: side-aware encoder, mono mixture (sidemap.py)
# The side-aware NODE_V2 run adds an attended-EAR head (signed left - right band-power lateralization). A mono mixture
# does not say which voice was on which side, so the filter also tracks that "side map" (fixed per trial) and learns it
# from the EEG: ear head ("left / right") x matcher ("voice A / voice B"). One encoder: convside gives e(t), h(t), ear.
SIDE_RUN = "convside_s0_fs"
BP_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30))       # ear head's band powers (copied from NODE_V2's config)
BP_TAPS, BP_AVG_S = 97, 1.0                          # causal FIR band-pass taps; causal power average (s)
LEFT_IDX = [i for i, c in enumerate(CHANNELS) if c[-1].isdigit() and int(c[-1]) % 2 == 1]   # 27 left electrodes
RIGHT_IDX = [MIRROR_PERM[i] for i in LEFT_IDX]
SIDEMAP_TAG = os.environ.get("SWITCH_TSE_SIDEMAP_TAG", "sidemap")                              # results/switch_tse/v2/sidemap_*, checkpoints/.../sidemap_*

# ================================================================ linear matcher head (linmatch.py)
# NODE_V2's nonlinear matcher scores AUC 0.75 on training stimuli but 0.55 on new ones (diagnose.py). A linear
# backward model generalises across stimuli: a causal linear filter over 0-0.5 s of the encoder's subject-adapted EEG
# reconstructs a few speech envelopes (learned linear mixes of the 28 Mel bands), compared with each talker by
# Pearson over 2 s. The encoder (C.SIDE_RUN, the one EEG encoder) stays frozen; only this head is trained.
LM_TAG = "linmatch"                                  # cache/.../evidence_linmatch.npz, checkpoints/.../linmatch_*.pt
LM_COMP = 4                                          # envelope components (averaged Pearson)
LM_LAG_S = 0.5                                       # EEG 0..0.5 s after the speech
LM_LR, LM_WD = 1e-3, 1e-2
LM_EPOCHS, LM_STEPS, LM_BATCH = 40, 200, 16
LM_PATIENCE = 6                                      # epochs without a better validation AUC
LM_TRAIN_ADAPTER = False                             # True: also fine-tune the encoder's subject adapter

# ================================================================ switching module (stay/switch semi-Markov filter)
SWITCH_RUN = "v2sw"                                  # name of the trained switching module's evidence / filter files
MAX_AGE_S = 40.0                                     # dwell ages >= this share the last hazard bin
FIT_STEPS = 400                                      # full-batch Adam steps on the validation listens
FIT_LR = 0.05
H0_REG = 1e-2                                        # keeps the learned dwell hazard close to the gamma fit
SMOOTH_REG = 1e-1                                    # and smooth over age
COMMIT_GRID = (0.5, 0.6, 0.7, 0.8)                   # commit a switch when P(other talker) passes this ...
REFRACTORY_GRID_S = (0.0, 1.0, 2.0)                  # ... and the last commit is at least this old
GAMMA_GRID = (0.0, 0.5, 1.0, 2.0)                    # guidance w = (1 - 2 P(other))_+ ** gamma; 0 = hard (always 1)
SWITCH_TOL_S = 5.0                                   # Sw-F1: a predicted switch within 5 s after the true one
MIN_SEG_S = 1.0
SI_SDR_CAP = 30.0
SEED = 0

# ================================================================ generator (model.py; trained by memgen.py)
CODEC_RATE = 50                                      # DAC 16 kHz: 1024-d latent every 320 samples
LATENT_DIM = 1024
N_QUANTIZERS = 9
WIN_S = 4.0                                          # window = 200 latent frames; streaming keeps the newest 1 s
GAIN_DB = 6.0
P_DROP = 0.15                                        # condition dropout: null token, target = the mixture
SIGMA0 = 0.5                                         # flow starts at the standardised mixture latent + this noise
N_STEPS = 16                                         # Euler steps when sampling (v1: 8)
HIDDEN, HEADS, BLOCKS = 640, 10, 12                  # transformer width / heads / blocks (v1: 512 / 8 / 8)
DROPOUT = 0.1

BATCH_SIZE = 16
WEIGHT_DECAY = 1e-2
EVAL_EVERY = 2                                       # epochs between sampled validation (SI-SDR)
N_VAL_CROPS = 96 if os.environ.get("SWITCH_TSE_MG_TAG", "memgen") == "memgen" else 192
GRAD_CLIP = 1.0


# ================================================================ Stage 1: switching (trained before the generator)
# NODE_V2's speech tower, matcher, e(t) head and hazard head + the filter, trained with the switching loss (BCE of the
# filter posterior through the forward recursion) + the matching loss, on 20 s crops of the training listens. Stage 1
# ends when the validation switching NLL reaches SW_TARGET_NLL or stops improving; then the filter's scalars are
# refitted on validation (switch.py) and Stage 2 (the generator, memgen.py) starts.
SW_TRAIN = ("tower.", "matcher.", "enc.head_e.", "enc.hazard.")
SW_OUT_S = 20.0
SW_BATCH = 16
SW_LR, SW_ENC_LR = 1e-3, 1e-4                        # new / pre-trained parts
SW_EPOCHS = 60                                       # upper bound
SW_STEPS = 200
SW_PATIENCE = 8                                      # epochs without a better validation NLL
SW_TARGET_NLL = 0.60                                 # "switch loss reduced to a certain level" (v1 best: 0.670)
SW_MATCH_W = 1.0
SW_BETA0 = 5.0                                       # initial evidence weight of the filter

# ================================================================ evaluation
LOOP_RUN = "auto"                                    # closed-loop evidence: "auto" = lower validation NLL of
                                                     # the Stage-1 module vs the NODE_V2 copy as loaded
START = "random"                                     # closed-loop start: "random" talker (neutral) or "mixture" (v1)
LOOP_EVIDENCE = "node"                               # closed loop: the filter fitted with NODE_V2 evidence (switch.py)
LOOP_BATCH = 8                                       # listens streamed in parallel
MEM_PAUSE_S = 2.0                                    # no refresh for this long after a commit

# ================================================================ generator loss (model.refine_losses) and the fixed post-filter
REFINE_W = 1.0                                       # weight of the waveform loss next to the flow loss
REFINE_SISDR_W = 0.05                                # inside it: -SI-SDR (dB) next to the Mel L1
REFINE_T_MIN = 0.5                                   # only items whose one-step estimate is meaningful
REFINE_CHUNK_S = 1.0                                 # decoded chunk (memory: the DAC decoder is backpropagated)
REFINE_MEL = ((512, 64), (1024, 80), (2048, 128))    # (n_fft, n_mels) of the Mel loss
PF_NFFT, PF_HOP = 512, 128                           # mask post-filter STFT at 16 kHz
PF_POWER = 1.0                                       # fixed post-filter mask power (chosen on validation)

# ================================================================ learned refiner (refiner.py): replaces the fixed post-filter
# A small TF network on the mixture STFT predicts a complex mask from the mixture, the generator's output and the
# remainder, FiLM-conditioned on the talker memory (the generator's pooled DAC-latent memory vector), trained with
# -SI-SDR. It starts at the fixed mask (power 1).
MG_TAG = os.environ.get("SWITCH_TSE_MG_TAG", "memgen")   # "memgen" = the original generator; another tag = the stabilised retrain
_ORIG = MG_TAG == "memgen"
_RFLONG = (not _ORIG) or os.environ.get("SWITCH_TSE_RF_LONG") == "1"   # refiner: longer training, more spectral weight
RF_GEN = f"{MG_TAG}_best.pt"                         # generator whose outputs are refined (DAC-latent memory)
RF_LOSS = os.environ.get("SWITCH_TSE_RF_LOSS", "sisdr")  # sisdr (original) | perc (SI-SDR + STOI + compressed-spectrum + Mel)
RF_TAG = ("refiner_perc" if RF_LOSS == "perc" else "refiner_dac") + ("" if _ORIG else f"_{MG_TAG}") + ("_long" if _ORIG and _RFLONG else "")   # checkpoints/.../<tag>_*
RF_CACHE = "refiner_dac" if _ORIG else f"refiner_{MG_TAG}"                                              # cache/.../<tag>_{train,val}.npz
RF_W_SISDR, RF_W_STOI, RF_W_COMP, RF_W_MEL = (0.05, 2.0, 4.0, 2.0) if _RFLONG else (0.05, 2.0, 2.0, 1.0)   # perc loss weights (retrain: more spectral)
RF_STEPS, RF_W = 8, 1.0                              # sampling settings chosen on validation
RF_VARIANTS = 2                                      # cached generator outputs per training window (memory, noise)
RF_CH, RF_DIL = 48, ((1, 1), (2, 2), (4, 4), (8, 8), (16, 16)) * 2
RF_BATCH, RF_LR, RF_WD = 6, 1e-3, 1e-4
RF_EPOCHS, RF_STEPS_PER_EPOCH, RF_PATIENCE = (40, 300, 6) if _RFLONG else (20, 300, 4)
RF_DEGRADE_P, RF_DEGRADE_MAX = 0.3, 0.3              # training: sometimes add a little of the other talker to the
                                                     # output (train-stimulus outputs are cleaner than new ones)

# ================================================================ generator training (memgen.py)
# The talker memory is the DAC latents of 3 s of a talker (the generator's own output, or the remainder after a
# switch), read by a learned attentive-statistics pooling inside the generator (model.MemPool).
# MG_TAG (above): checkpoints/.../<tag>_{best,last}.pt, results/.../*_<tag>.*
MG_MEM_S = 3.0                                       # memory length (s) = 150 DAC frames
MEM_HOP_S = 0.5                                      # grid of memory windows in the clean tests
MG_INIT = "memgen_best.pt"                           # warm start when it exists (a rerun fine-tunes it further);
                                                     # None or missing: every weight new
MG_LEAK_MAX = 0.3                                    # training memory: + up to 0.3 x the other talker's waveform
MG_LR_NEW, MG_LR_OLD = (5e-4, 5e-5) if _ORIG else (2e-4, 2e-5)   # pooling (new) / the rest (pre-trained)
MG_EMA = 0.0 if _ORIG else 0.999                     # EMA of the weights (validated and saved); 0 = off
MG_COSINE = not _ORIG                                # cosine decay of the learning rates over all epochs
MG_SCORE_STOI = 0.0 if _ORIG else 20.0               # checkpoint score = val SI-SDR + this x val STOI
MG_EPOCHS, MG_STEPS, MG_PATIENCE = (12, 400, 3) if _ORIG else (40, 400, 5)        # patience in sampled evaluations (every EVAL_EVERY epochs);
                                                     # 12 epochs: ~8 min each while the GPU is shared

