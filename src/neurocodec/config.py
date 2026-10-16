"""Every setting of the switch-aware NeuroCodec pipeline. Scripts are run from src/neurocodec/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (contains dataset/, checkpoints/)
AUDIO_DIR = ROOT / "dataset" / "audio"              # mixed_XXX.wav, dichotic stereo, 16 kHz
EEG_DIR = ROOT / "dataset" / "eeg"                  # S<n>/S<n>.mat
STIMLIST = ROOT / "dataset" / "StimList.xlsx"       # Trigger -> MixFile / EarCondition

CACHE_DIR = ROOT / "cache" / "neurocodec"
AUDIO_CACHE = CACHE_DIR / "audio"
EEG_CACHE = CACHE_DIR / "eeg"
INDEX_JSON = CACHE_DIR / "index.json"
CKPT_DIR = ROOT / "checkpoints" / "neurocodec"
OUT_DIR = ROOT / "results" / "neurocodec"

# ================================================================= data
SUBJECTS = [f"S{i}" for i in range(1, 19)]
N_EEG_CHANNELS = 62
EEG_FS = 128
TRIAL_SAMPLES = 7680                                # 60 s
BANDPASS = (0.5, 32.0)                              # Hz, applied after common-average reference

# 179 / 184 mark attention switches; the code names the ear attended from then on. The stimuli are
# dichotic, so the stereo channels of mixed_XXX.wav are the two talkers and the attended waveform
# is the left or the right channel (EarCondition says which gender sits on which side).
LABEL_CODES = {179: 0, 184: 1}                      # 0 = LEFT ear / channel 0, 1 = RIGHT / channel 1
LEADIN_FILL_S = 3.0                                 # first marker this early -> held from t=0
SWITCH_XFADE_S = 0.05                               # cross-fade of the target at a switch
MIN_KNOWN_FRAC = 0.8                                # windows need >=80% known attention
MIN_REF_RMS = 1.5e-3                                # metrics skip ~silent attended references

# ================================================================= codec (frozen DAC)
CODEC_SR = 16000
CODEC_RATE = 50                                     # latent frames / s (hop 320)
N_QUANTIZERS = 9
LATENT_DIM = 1024

# ================================================================= windows
WIN_S, HOP_S = 4.0, 1.0
EEG_WIN = int(WIN_S * EEG_FS)                       # 512
AUD_WIN = int(WIN_S * CODEC_SR)                     # 64000
LAT_WIN = int(WIN_S * CODEC_RATE)                   # 200

# ================================================================= model
MODEL_HIDDEN = 256
MODEL_BLOCKS = 4                                    # CM-S3 blocks
MODEL_HEADS = 4
D_STATE = 16
DROPOUT = 0.1
ATTN_WINDOW_S = 1.0         # each audio frame attends to EEG within +/-1 s (None -> global)
EEG_BIMAMBA = True          # bidirectional selective SSM in the EEG encoder
SUBJECT_FILM = True         # per-subject FiLM + electrode gain in the EEG encoder
STATE_HEAD = True           # frame-wise attended-ear classifier on the EEG branch
STATE_FEEDBACK = True       # feed its posterior back into the EEG features

# ================================================================= training
DEVICE = "cuda"
SEED = 1234
BATCH_SIZE = 8
NUM_WORKERS = 6
LR = 3e-4
EEG_LR_SCALE = 0.3          # EEG encoder LR = LR * this when it starts from the pretrained probe
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 5.0
AMP = True                  # bf16 autocast
STEPS_PER_EPOCH = 400
VAL_STEPS = 60
SWITCH_OVERSAMPLE = 0.40    # fraction of training windows forced to contain a switch

# The poster's training schedule. Loss weights per phase ("ramp" = 0 -> the *_MAX value across the
# phase). "train" says what is updated: the NeuroCodec ("gen"), the discriminator ("disc"), or both.
#   latent : L1 on the DAC latent of the attended talker
#   mel    : multi-resolution log-mel L1 on the decoded waveform
#   sisdr  : -SI-SDR (dB) of the decoded waveform against the attended talker
#   state  : attended-ear CE of the EEG head (what keeps the EEG encoder tuned to the 179/184 timeline)
#   adv/fm : LSGAN generator loss / discriminator feature matching (MPD + multi-band STFT disc)
PHASES = [
    dict(name="latent",        epochs=10, train="gen",  latent=1.0, mel=0.0,    sisdr=0.0,    state=0.5),
    dict(name="mel_rampup",    epochs=8,  train="gen",  latent=1.0, mel="ramp", sisdr="ramp", state=0.3),
    dict(name="mel_hold",      epochs=12, train="gen",  latent=1.0, mel=1.0,    sisdr=1.0,    state=0.2),
    dict(name="disc_pretrain", epochs=3,  train="disc", latent=1.0, mel=1.0,    sisdr=1.0,    state=0.2),
    dict(name="adv_rampup",    epochs=5,  train="both", latent=1.0, mel=1.0,    sisdr=1.0,    state=0.2,
         adv="ramp", fm="ramp"),
    dict(name="adv_converge",  epochs=12, train="both", latent=1.0, mel=1.0,    sisdr=1.0,    state=0.2,
         adv=1.0, fm=1.0),
]
# Weights are multiplied by these maxima. DAC trains with mel 15 : fm 2 : adv 1, i.e. relative to a
# mel weight of 1 the GAN terms are small; SI-SDR is in dB, so 0.05 x ~3 dB is comparable to the mel L1.
W_MEL_MAX = 1.0
W_SISDR_MAX = 0.05
W_ADV_MAX = 0.1
W_FM_MAX = 0.2
MEL_BANDS = [32, 64, 128]
MEL_NFFT = [256, 512, 1024]
DISC_LR = 1e-4
DISC_CROP_S = 1.0           # the discriminator sees a random 1 s crop of each 4 s window

CKPT_EVERY_STEPS = 250
KEEP_EPOCH_CKPTS = 5
EARLY_STOP_PATIENCE = 6             # last phase only
MONITOR = "val/si_sdr_i"    # selects best.pt (higher is better)

# ================================================================= splits
# By StimList TrialID, so a stimulus never appears in two splits. TrialIDs 1-2 were never recorded.
VAL_TRIALS = [3, 11, 19, 27, 35, 43, 51, 59]
TEST_TRIALS = [7, 15, 23, 31, 39, 47, 55, 61]
HOLDOUT_SUBJECTS = []       # e.g. ["S17", "S18"] for a cross-subject test

# ================================================================= per-epoch output progress
# Whole validation trials reconstructed after every epoch -> results/neurocodec/progress/
PROGRESS_TRIALS = [("S8", 0), ("S1", 0)]       # (subject, n-th validation trial of that subject)

# ================================================================= checkpoints used downstream
EEG_PRETRAINED = CKPT_DIR / "eeg_encoder_pretrained.pt"     # written by pretrain_eeg.py
CHECKPOINT = CKPT_DIR / "best.pt"                           # loaded by evaluate.py / infer.py
