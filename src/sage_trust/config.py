"""Paths and hyper-parameters of SAGE-TRUST (SAGE gate + the two-stage TRUST-TSE training recipe).

Run every script from inside this folder:  cd src/sage_trust ; PY=../../.venv/bin/python
The SAGE hyper-parameters are copied from src/sage/sage.ipynb ("paper-faithful" EEG-only gate); the TRUST
ones from the paper (Shin et al., arXiv 2606.24164). Deviations are marked  # DEVIATION.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EEG_DIR = ROOT / "dataset" / "eeg"
AUDIO_DIR = ROOT / "dataset" / "audio"
STIMLIST = ROOT / "dataset" / "StimList.xlsx"

CACHE_DIR = ROOT / "cache" / "sage_trust"
CKPT_DIR = ROOT / "checkpoints" / "sage_trust"
RESULT_DIR = ROOT / "results" / "sage_trust"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- dataset facts (same as src/flowtse/config.py)
SUBJECTS = [f"S{i}" for i in range(1, 19)]
N_CH, FS, TRIAL_SAMPLES = 62, 128, 7680
LABEL_CODES = {179: 1.0, 184: 0.0}      # SAGE convention: gate = P(attend LEFT); 179 = left, 184 = right
MAX_START_OFFSET = 64                   # a later stimulus trigger is treated as offset 0 (src/saasdnet)
AUDIO_SR = 8000                         # TRUST-TSE works on 8 kHz mono; dichotic wavs are 16 kHz
MEL_BINS, MEL_NFFT, MEL_HOP = 80, 200, 80   # 25 ms window, 10 ms hop (paper, supplementary A.1) -> 100 frames/s
MEL_RATE = AUDIO_SR // MEL_HOP


@dataclass
class Cfg:
    # --- SAGE (identical to the notebook)
    window_s: float = 4.0
    stride_s: float = 2.0
    debounce_s: float = 0.5
    feature_dim: int = 64
    gate_hidden: int = 32
    max_shift: int = 32
    diffusion_radius: int = 32
    diffusion_center_chunk: int = 1024
    diffusion_peak_threshold: float = 0.5
    sigma_min: float = 1.0
    sigma_max: float = 16.0
    tau0: float = 1.0
    lambda_temp: float = 1.0
    dropout: float = 0.10
    gamma_tv: float = 0.05
    gamma_unc: float = 0.05
    beta_switch: float = 0.8
    mc_train: int = 5
    mc_eval: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100                   # DEVIATION: notebook 200 / patience 100; shortened for 3 seeds x 3 arms
    patience: int = 20
    # --- TRUST stage 1 (contrastive pre-training)
    embed_dim: int = 48                 # D of the paper's encoders
    tau: float = 0.07
    n_neg: int = 7                      # attended-stream negatives per EEG window
    neg_min_gap_s: float = 4.0          # negatives never overlap the positive window (>= one window away)
    neg_same_ear: bool = True           # True = paper-faithful (negatives share the positive's attended ear); False = ablation
    s1_epochs: int = 50
    s1_patience: int = 10
    s1_lr: float = 5e-4
    s1_batch: int = 32                  # DEVIATION: paper 64; each item carries 1 + n_neg mel windows
    # --- TRUST stage 2 (confidence weighting)
    kappa: float = 5.0
    ft_enc_lr: float = 1e-5             # fine-tune variant (trustft_*): encoder lr; the gate keeps `lr`
    # --- misc
    num_workers: int = 2
    amp: bool = True

    @property
    def win(self):
        return int(round(self.window_s * FS))

    @property
    def stride(self):
        return int(round(self.stride_s * FS))
