"""gen_switch_tse configuration: NeuroDAC-Flow (Docs/NeuroDAC_Flow_extractor_design.pdf).

The generator makes BOTH voices of the mono mixture (two lanes, flow matching on DAC latents); a small cleaner puts
the mixture's phase back; the EEG only chooses which voice to play (brain side reused from switch_tse).
Run everything from this folder:  cd src/gen_switch_tse ; PY=../../.venv/bin/python
"""
import os
from pathlib import Path

DEVICE = os.environ.get("NDF_DEVICE", "cuda")              # "cpu" for smoke tests while the GPU is busy

# ================================================================ paths
ROOT = Path(__file__).resolve().parents[2]
VERSION = "ndf"                                      # NeuroDAC-Flow; the earlier gen_switch_tse outputs stay outside
CACHE_DIR = ROOT / "cache" / "gen_switch_tse" / VERSION
CKPT_DIR = ROOT / "checkpoints" / "gen_switch_tse" / VERSION
OUT_DIR = ROOT / "results" / "gen_switch_tse" / VERSION
AUDIO_DIR = ROOT / "dataset" / "audio"               # mixed_NNN.wav: ch0 = left talker, ch1 = right talker
STIMLIST = ROOT / "dataset" / "StimList.xlsx"
NODE_CKPT = ROOT / "checkpoints" / "NODE_V2"         # READ ONLY: trained NODE_V2 weights (the one EEG encoder)
NODE_CACHE = ROOT / "cache" / "Encoder_NODE"         # READ ONLY: EEG + listens.json (the split every folder shares)
# READ ONLY: switch_tse v2 parts that are reused as they are
ST_CKPT = ROOT / "checkpoints" / "switch_tse" / "v2"     # refine_best.pt (generator warm start), filter_*.pt
ST_CACHE = ROOT / "cache" / "switch_tse" / "v2"          # ecapa.npz, latent_stats.npz, mel_stats.npz, evidence_*.npz
ST_OUT = ROOT / "results" / "switch_tse" / "v2"          # switch_oracle_*.json (filter thresholds fitted on val)
SGAD_DECISIONS = ROOT / "cache" / "sgad" / "decisions_fctnet_loao_mel_hsmm.npz"
INIT_CANDIDATES = [ST_CKPT / "refine_best.pt",       # lanes start as switch_tse's single-voice generator: the first
                   ST_CKPT / "best.pt",              # file that exists (refine_best.pt / best.pt were deleted on
                   ST_CKPT / "memgen_best.pt"]       # 10 Dec 18:30; memgen_best.pt: the same network with a DAC-latent
                                                     # memory instead of the photo projection, which is then learned)

# ================================================================ dataset facts
EEG_FS = 128
TRIAL_SAMPLES = 7680
SR = 16000
METRIC_SR = 8000
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]         # StimList TrialID (same split as switch_tse and NODE_V2)
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]
NORMALIZE = True                                     # both talkers to the same active level, mixture re-made
TARGET_DB = -28.0
ACTIVE_RANGE_DB = 40.0

# ================================================================ codec and latents
CODEC_RATE = 50                                      # DAC 16 kHz: 1024-d latent every 320 samples
HOP = SR // CODEC_RATE
LATENT_DIM = 1024
N_QUANTIZERS = 9                                     # decode: re-quantise with this many codebooks (as switch_tse)
WIN_S = 4.0                                          # 200 latent frames; streaming keeps the newest 1 s
WIN_N = int(WIN_S * SR)
WIN_F = int(WIN_S * CODEC_RATE)

# ================================================================ voice memory (photo + bank)
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
EMB_DIM = 192
ENR_WIN_S, ENR_HOP_S = 3.0, 0.5                      # photos: 3 s of a talker on a 0.5 s grid (ecapa.npz)
BANK_S = 8.0                                         # memory bank: up to the last 8 s of the voice's DAC latents
BANK_F = int(BANK_S * CODEC_RATE)                    # 400 frames
BANK_MIN_S = 2.0                                     # training banks: 2-8 s of the same talker
LEAK_MAX = 0.3                                       # photo spoiling: up to 30 % of the other voice
EMB_NOISE = 0.02
BANK_SWAP_MAX = 0.2                                  # bank spoiling: up to 20 % of frames from the other voice
BANK_NOISE_MAX = 0.3                                 # + Gaussian noise (std, standardised latent units)
BANK_DROP = 0.1                                      # no bank at all (photo only)
P_DROP = 0.15                                        # no memory for either lane; both targets = the mixture
P_REMIX = 0.7                                        # training crop: man of one stimulus + woman of another
GAIN_DB = 6.0                                        # global gain
TALKER_DB = 2.0                                      # extra gain per talker

# ================================================================ generator (two lanes, flow matching)
SIGMA0 = 0.5                                         # flow starts at the standardised mixture latent + this noise
N_STEPS = 8                                          # Euler steps (8 beat 16 and 32 in switch_tse)
HIDDEN, HEADS, BLOCKS = 640, 10, 12                  # = switch_tse v2, so its weights initialise the lanes
DROPOUT = 0.1
XBAND_F = 25                                         # cross-lane attention band: +-0.5 s

BATCH_SIZE = 4                                       # mixtures per step (fits ~7 GB beside other jobs)
LR = 5e-5                                            # pre-trained parts (warm start)
LR_NEW = 2e-4                                        # new parts (cross-lane, memory attention)
WEIGHT_DECAY = 1e-2
WARMUP_STEPS = 300
EPOCHS = 30
STEPS_PER_EPOCH = 800
PATIENCE = 8                                         # epochs without a better val SI-SDR
GRAD_CLIP = 1.0
N_VAL_CROPS = 48                                     # fixed validation mixtures (both lanes scored)

# losses: flow + sound (decoded one-step estimate) + "adds up" (decoded A + B = mixture)
WAVE_W = 1.0
WAVE_SISDR_W = 0.05                                  # inside the sound loss: -SI-SDR (dB) next to the Mel L1
MC_W = 0.5                                           # "adds up" loss weight
WAVE_T_MIN = 0.5                                     # only items whose one-step estimate is meaningful
WAVE_CHUNK_S = 1.0                                   # decoded chunk (the DAC decoder is back-propagated)
REFINE_MEL = ((512, 64), (1024, 80), (2048, 128))

# ================================================================ cleaner (learned mask on the mixture STFT)
PF_NFFT, PF_HOP = 512, 128
CL_CH, CL_DIL = 48, ((1, 1), (2, 2), (4, 4), (8, 8), (16, 16)) * 2
CL_BATCH, CL_LR, CL_WD = 8, 1e-3, 1e-4
CL_EPOCHS, CL_STEPS, CL_PATIENCE = 25, 250, 6
CL_VARIANTS = 2                                      # cached generator outputs per training window
CL_DEGRADE_P, CL_DEGRADE_MAX = 0.3, 0.3              # sometimes leak the other voice into an output (new stimuli
                                                     # are extracted less cleanly than training stimuli)

# ================================================================ brain side (switch_tse v2, reused as it is)
MODEL_FS = 64
WARMUP_S = 2.0
DEC_WIN_S, DEC_HOP_S = 2.0, 0.25                     # matching margin over the last 2 s, a decision every 0.25 s
NODE_RUN = "conv_s0_fs"                              # side-blind NODE_V2 run
NODE_STAGE = 2
SIDE_RUN = "convside_s0_fs"                          # side-aware run (only named by eeg.py; not used here)
LOOP_RUN = "node_pretrained"                         # evidence / filter chosen on validation by switch_tse
                                                     # (val NLL 0.670 vs 0.676 for its Stage-1 module)
N_CH = 62
N_VIRTUAL, D_FEAT, K_CTRL = 32, 64, 64
D_FAST, D_SLOW, EEG_EMB = 64, 32, 64
EEG_DROPOUT = 0.2
MAX_LAG, LAG_STEP, SCALE_INIT = 32, 2, 10.0
BP_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30))
BP_TAPS, BP_AVG_S = 97, 1.0
CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3",
    "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5",
    "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2"]
_mirror = lambda ch: ch if not ch[-1].isdigit() else ch[:-1] + str(int(ch[-1]) + 1 if int(ch[-1]) % 2 else int(ch[-1]) - 1)
MIRROR_PERM = [CHANNELS.index(_mirror(c)) for c in CHANNELS]
LEFT_IDX = [i for i, c in enumerate(CHANNELS) if c[-1].isdigit() and int(c[-1]) % 2 == 1]
RIGHT_IDX = [MIRROR_PERM[i] for i in LEFT_IDX]
MAX_AGE_S = 40.0
SWITCH_TOL_S = 5.0
MIN_SEG_S = 1.0
SI_SDR_CAP = 30.0
SEED = 0

# ================================================================ closed loop (evaluate.py --mode loop)
T_START = 4.0                                        # 0-4 s: play the mixture, bootstrap the voice memory
SEPARATOR = "speechbrain/sepformer-whamr16k"         # bootstrap only (first 4 s); downloaded on first use
MEM_RHO = 0.2                                        # photo refresh per confident block: e <- norm(0.8 e + 0.2 a)
MEM_DISTINCT = 0.6                                   # confident block: cos(photo A, photo B) below this
COLLAPSE_COS, COLLAPSE_BLOCKS = 0.8, 3               # photos this similar for this many blocks -> bootstrap again
XFADE_S = 0.05
LOOP_BATCH = 8                                       # stimuli streamed in parallel

# FCTNet + causal HSMM adapter.  SGAD predicts attended physical side; NeuroDAC-Flow's stable slots are ordered
# by speaker sex on AASD (slot 0 male, slot 1 female), so left_gender maps side decisions to generated slots without
# consulting the test attention labels or clean reference audio.  Threshold/refractory/gamma are selected on the
# validation listens by evaluate_fctnet.py.
FCT_THETA_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
FCT_REFRACTORY_GRID_S = (0.0, 0.5, 1.0, 2.0)
FCT_GAMMA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
FCT_PRIOR_GAMMA = 0.5                               # fixed before this run: original NODE_V2 player's gate
