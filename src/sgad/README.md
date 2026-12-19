# SGAD on the AASD dataset

State-Guided Adaptive Decision (Ding et al., 2026) for EEG-based auditory attention switch decoding, run on
the left/right AASD dataset. Run every command from the project root.

The decision layer is now an **HSMM** (`sgad_hsmm.py`), which replaces the paper's SGAD layer. It works on the
same frozen evidence δ_t, needs no training and outputs **P(right)** per window, so a downstream extraction model
can hedge when it is unsure. The paper's SGAD is kept for comparison.

| | HSMM decision layer |
|---|---|
| State | attended side × time since the current attention segment started |
| Duration prior | gamma fitted to the training streams' attention segments (shape ≈ 4, scale ≈ 2.5 s, mean 9.8 s): switching again right after a switch is unlikely |
| Evidence | δ_t ~ N(μ_side, σ), fitted on validation; log-likelihood ratio scaled by τ (overlapping windows are not independent), τ chosen on validation log-likelihood |
| Output | causal filter by default; `lag` 1 s / 2 s = fixed-lag smoother (decides later, more accurate); hard decision = P(right) > 0.5 |

## Evaluate the decision layers (no training, ~3 min)

```bash
.venv/bin/python src/sgad/evaluate_sgad.py
```

Loads the trained encoders in `checkpoints/sgad/` and compares, on the same evidence, the HSMM (causal, 1 s and
2 s lag), a constant-hazard HMM, the paper's SGAD and the WD / PBD / EBD baselines. It reports accuracy, switch F1,
**false switches per trial** (each one is an audible jump to the other talker in extraction), switch delay and the
calibration error (ECE) of P(right), per protocol and per subject, and writes
`results/sgad/decision_layers_<encoder>_<speech>.{md,json}`. Options: `--protocols loao`, `--folds 0 1`,
`--encoder cnnt_lite`, `--speech w2v`, `--window_sec 2`.

## Export decisions for an extraction model

```bash
.venv/bin/python src/sgad/export_decisions.py                  # HSMM, causal -> cache/sgad/decisions_fctnet_loao_mel_hsmm.npz
.venv/bin/python src/sgad/export_decisions.py --lag_sec 2      # HSMM deciding 2 s late
.venv/bin/python src/sgad/export_decisions.py --decision sgad  # paper's SGAD (hard decisions only)
.venv/bin/python src/sgad/export_decisions.py --run_name fctnet_loao_mel_ndf  # a separately named retraining
```

LOAO: every trial is decoded by the fold that never saw its stimulus. Keys `<subject>_trial<NN>__{starts, p_right,
pred, y}`: window start (EEG sample, 128 Hz, windows 1 s long every 0.2 s), P(right), hard decision, true side.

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
validation accuracy, test accuracy, Sw-F1, false switches per trial and switch delay:

| Decision layer | What it is |
|---|---|
| HSMM / HSMM lag 1 s, 2 s / HMM | `--variants hsmm`: the decision layer that replaces SGAD (see top); the causal HSMM is stored as `test_hsmm` |
| SGAD (paper) | the paper's SGAD; stored as `test` |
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

## Current results

Decision layers on the `fctnet` Mel 1 s encoders (`evaluate_sgad.py`, mean over 3 folds; true switches per trial
5.0; full tables with baselines and per-subject accuracy in `results/sgad/decision_layers_fctnet_mel.md`):

| Decision layer | LOTO accuracy | LOAO accuracy | LOAO Sw-F1 | LOAO false switches / trial | LOAO ECE |
|---|---|---|---|---|---|
| **HSMM (causal, default)** | **64.9 ± 0.5%** | **64.0 ± 0.7%** | 0.421 | **8.5** | 0.021 |
| HSMM lag 1 s | 66.4 ± 0.6% | 65.1 ± 0.9% | 0.439 | 6.0 | 0.034 |
| HSMM lag 2 s | 66.6 ± 0.7% | 65.2 ± 1.2% | 0.434 | 4.4 | 0.048 |
| HMM (constant hazard) | 61.4 ± 0.6% | 60.6 ± 0.8% | 0.373 | 7.3 | 0.062 |
| SGAD (paper) | 62.9 ± 0.6% | 62.1 ± 0.5% | 0.260 | 25.6 | – |
| EBD (best fixed baseline) | 63.6 ± 0.8% | 62.5 ± 0.8% | 0.319 | 17.0 | – |

Even with the true switch times, the encoder's evidence gives the right side of a segment only ~70 % of the time,
so further gains have to come from the encoder.

Paper SGAD accuracy per encoder / speech feature (`summarize_results.py`):

| Encoder | Speech / window | LOTO | LOAO |
|---|---|---|---|
| `fctnet` (default) | Mel, 1 s | 62.9 ± 0.6% | 62.1 ± 0.5% |
| `fctnet` | wav2vec, 1 s | – | 59.2 ± 0.5% |
| `fctnet` | wav2vec, 2 s | – | fold 0: 61.2% |
| `cnnt_lite` | wav2vec, 1 s | 61.8 ± 0.5% | 59.7 ± 0.9% |
| `cnnt` (faithful CNNT) | wav2vec, 1 s | – | 50.2% (chance) |

`cnnt_lite` is a lighter encoder that is not in the paper. The other differences from the paper are listed in
each file's docstring. `python src/sgad/summarize_results.py` rebuilds the full table.
