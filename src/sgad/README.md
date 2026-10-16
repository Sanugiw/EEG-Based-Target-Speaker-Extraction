# SGAD on the AASD dataset

State-Guided Adaptive Decision (Ding et al., 2026) for EEG-based auditory attention switch decoding, run on
the left/right AASD dataset. Run every command from the project root.

## Check accuracy (no training, ~15 s)

```bash
.venv/bin/python src/sgad/evaluate_sgad.py
```

Loads the trained checkpoints in `checkpoints/sgad/` and prints SGAD accuracy per fold, mean ± std over
folds, and per subject, for LOTO and LOAO. Options: `--protocols loao`, `--folds 0 1`, `--encoder cnnt_lite`,
`--speech w2v`, `--window_sec 2`.

## Train and evaluate

The EEG encoder is FCTNet (Ding et al., IEEE TBME 2025), as used in the SGAD paper: frequency attention
(one sigmoid weight per sub-band) -> variance-based channel attention -> three temporal convolutions
(kernel 17, 2d/4d/d channels, dropout 0.5) + 8-head self-attention with LayerNorm and a residual. `--encoder`
also accepts `cnnt` and `cnnt_lite`.

```bash
.venv/bin/python src/sgad/train_sgad.py --protocol loto     # ~10-20 min per fold, 3 folds
.venv/bin/python src/sgad/train_sgad.py --protocol loao     # ~10-20 min per fold, 3 folds
.venv/bin/python src/sgad/summarize_results.py              # accuracy table -> results/sgad/summary.md
```

Speech features default to the 28-band Mel spectrogram (`cache/audio_feats.npz`, the FCTNet paper's Mel
setting); the paper's wav2vec features are `--speech_file cache/sgad/speech_w2v.npz`. On LOAO fold 0, Mel gives
62.9 % SGAD accuracy vs 59.7 % for wav2vec. Run names say which was used:
`<encoder>_<protocol>_<mel|w2v>[_w<window>s]`, e.g. `fctnet_loao_mel`, `fctnet_loao_w2v_w2s` (2 s windows).

On a shared GPU add `--eeg_on_cpu` (EEG kept in CPU memory: ~1.5 GB of GPU instead of ~7 GB, about 1.5-2x
slower, same results).

Each run trains the EEG and speech encoders, then one SGAD per window W in {5, 10, 15, 20, 25}.

Every fold also compares, on the same frozen evidence (no extra encoder training), and logs a table of
validation accuracy, test accuracy, Sw-F1 and switch delay:

| Decision layer | What it is |
|---|---|
| SGAD (paper) | the paper's SGAD; this is the reported `test` result |
| SGAD (improved) | CSD also sees the margin δ; δ rescaled (learnable); confidence term in the gate; positive-weighted L_state |
| WD / PBD / EBD | fixed baselines: per-window sign / switch after K agreeing windows / fixed EMA α (K, α chosen on validation) |

`--crossfit 3` trains the improved SGAD on out-of-fold training margins (3 extra encoders per fold, ~4x stage-1
time): in-sample margins are more reliable than test margins, so SGAD otherwise learns to over-trust them.
`--variants paper` runs the paper SGAD only. It keeps
the W with the best validation accuracy and reports SGAD test accuracy. Outputs:
`results/sgad/<run>.{json,log}` and `checkpoints/sgad/<run>_fold<k>_*.pt`.

| Protocol | What is held out |
|---|---|
| `loto` | a random third of every subject's trials |
| `loao` | 20 of the 60 stimuli, for every subject |
| `si`   | one subject and one audio partition (reports LOSO and LOSAO; 54 folds - pass `--folds`) |

Run one training at a time: two at once can run out of GPU or host memory on this machine.

## One-off setup (already done)

- EEG cache: `src/saasdnet/prepare_data.py` writes `cache/meta.pkl` and `cache/S*_bands.npy`.
- Mel features: written by the same `prepare_data.py` to `cache/audio_feats.npz`.
- wav2vec features (optional): `.venv/bin/python src/sgad/extract_w2v.py` writes `cache/sgad/speech_w2v.npz`
  (downloads wav2vec 2.0, about 1.2 GB).

## Current results (SGAD accuracy)

| Encoder | Speech / window | LOTO | LOAO |
|---|---|---|---|
| `fctnet` (default) | Mel, 1 s | 62.9 ± 0.6% | 62.1 ± 0.5% |
| `fctnet` | wav2vec, 1 s | – | 59.2 ± 0.5% |
| `fctnet` | wav2vec, 2 s | – | fold 0: 61.2% |
| `cnnt_lite` | wav2vec, 1 s | 61.8 ± 0.5% | 59.7 ± 0.9% |
| `cnnt` (faithful CNNT) | wav2vec, 1 s | – | 50.2% (chance) |

`cnnt_lite` is a lighter encoder that is not in the paper. The other differences from the paper are listed in
each file's docstring. `python src/sgad/summarize_results.py` rebuilds the full table.
