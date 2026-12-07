"""Paths and hyper-parameters of trust_tse: a small EEG-guided target-speech-extraction model for AASD, trained
(A) end-to-end, (B) two-stage, (C) two-stage + confidence weighting (TRUST-TSE, Shin et al., arXiv 2606.24164).

Run every script from inside this folder:  cd src/trust_tse ; PY=../../.venv/bin/python
Architecture sizes follow the paper's supplement (Tables S1 / S2, DPRNN of NeuroHeed); deviations: # DEVIATION.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EEG_DIR, AUDIO_DIR, STIMLIST = ROOT / "dataset" / "eeg", ROOT / "dataset" / "audio", ROOT / "dataset" / "StimList.xlsx"
SRC_CACHE = ROOT / "cache" / "sage_trust"            # eeg_S*.npy + listens.json (read only; built by src/sage_trust/data.py)
CACHE_DIR = ROOT / "cache" / "trust_tse"             # waves.npy (8 kHz clean ears), eeg_stats.npz
CKPT_DIR, RESULT_DIR = ROOT / "checkpoints" / "trust_tse", ROOT / "results" / "trust_tse"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SUBJECTS = [f"S{i}" for i in range(1, 19)]
N_CH, FS, TRIAL = 62, 128, 7680                      # EEG channels, EEG rate, samples per 60 s trial
SR = 8000                                            # audio rate (paper: 8 kHz); dichotic wavs are 16 kHz
SPLIT_VAL = {3, 11, 19, 27, 35, 43, 51, 59}          # StimList TrialID split shared with diffusion / flowtse
SPLIT_TEST = {7, 15, 23, 31, 39, 47, 55, 61}


@dataclass
class Cfg:
    # windows (paper: fixed-target windows; 2 s here because AASD switches attention every ~10 s)
    win_s: float = 2.0
    hop_train_s: float = 1.0
    hop_val_s: float = 4.0
    hop_test_s: float = 2.0
    purity: float = 0.8                              # a window needs >= 80 % of one ear attended (flowtse convention)
    # EEG encoder F_theta (Table S1) and audio encoder H_psi (Table S2)
    eeg_dim: int = 48
    eeg_kernel: int = 15
    eeg_dropout: float = 0.15
    # extractor G_phi (NeuroHeed DPRNN)
    enc_dim: int = 64
    enc_kernel: int = 20
    enc_stride: int = 10
    hidden: int = 128
    chunk: int = 100
    blocks: int = 6                                  # paper R = 6
    # stage 1 (contrastive)
    tau: float = 0.07
    n_neg: int = 7
    s1_lr: float = 5e-4
    s1_batch: int = 32                               # DEVIATION: paper 64 (each item carries 1 + n_neg mel windows)
    s1_steps: int = 500                              # DEVIATION: an "epoch" is a fixed number of random steps
    s1_epochs: int = 50
    s1_patience: int = 10
    # stage 2 / end-to-end
    lr: float = 3e-4
    batch: int = 8
    steps: int = 1000                                # DEVIATION: an "epoch" is 1000 random steps, not a full pass
    epochs: int = 100                                # paper: up to 100 epochs, early stopping patience 10
    patience: int = 10
    kappa: float = 5.0
    clip: float = 5.0
    workers: int = 3
    amp: bool = True

    @property
    def win(self):                                   # EEG samples per window
        return int(round(self.win_s * FS))

    @property
    def wav(self):                                   # audio samples per window
        return int(round(self.win_s * SR))
