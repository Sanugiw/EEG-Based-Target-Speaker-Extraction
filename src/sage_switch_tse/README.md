# sage_switch_tse — SAGE's switch detector inside switch_tse's stay/switch filter

Lives in `AASD_Transformer/src/sage_switch_tse`; reads the rest of the repo (dataset, EEG cache, cached NODE_V2 evidence) read-only; nothing there was changed.
Run with the AASD venv python (not modified): `PYTHONDONTWRITEBYTECODE=1 $PY train.py --stage detector --seed 0; $PY evaluate.py --seeds 0`.

Files: `config.py`, `data.py`, `model.py` (causal SAGE blocks, soft gate, losses), `train.py` (detector), `switching.py`
(vendored switch_tse filter + uncertainty trust + metrics), `evaluate.py`. Results: `results/dev_s0.json`.

## Method
- Detector (59k params): SAGE feature extractor -> **causal** latency alignment (shifts 0..0.25 s) -> causal dilated TCN (~8 s)
  -> p_sw(t). Trained to flag "a switch happened ~1 s ago" (soft Gaussian bump), side-agnostic; hemisphere-mirror,
  channel-drop and noise augmentation; SAGE's switch-aware TV + MC-dropout-weighted smoothness losses.
- Filter: switch_tse's HSMM filter; hazard = h0[age] + w * z(logit p_sw) * exp(-kappa * u), u = MC-dropout std (SAGE uncertainty
  strategy). 'Which talker' evidence is unchanged (NODE_V2 margin). Soft gate: g = sigmoid(alpha / (tau0 + lam p_sw + mu u)),
  alpha = filter log-odds of staying with the memory talker.
- Training: stage 1 detector on train listens (early stop on val AP); stage 2 filter scalars and gate/commit settings on val;
  test used once. Stage 3 (end-to-end fine-tune) NOT implemented. Split = switch_tse's stimulus-disjoint split.
- Evaluation uses switch_tse's oracle-extractor metrics, not the closed loop with the generator (not run).

## Results (final: 3-seed detector ensemble, 144 test listens, switch_tse protocol: train / val fit / test once)
Detector fitted on train stimuli; ridge decoder, filter scalars, commit/gate settings on val; test reported once. Raw: `results/final.json`.

**Switch signal alone** (AUC for steps within 3 s after a true switch; event F1 at a val-tuned threshold)
| | AUC | F1 | P / R |
|---|---|---|---|
| NODE_V2 hazard (switch_tse) | 0.754 | 0.49 | 0.56 / 0.44 |
| SAGE-switch p_sw | **0.821** | **0.71** | 0.72 / 0.70 |

**Which-talker evidence (AUC, test)**: NODE_V2 margin 0.552; ridge envelope decoder 0.534 (train 0.575); SAGE alpha ear head
0.764 (**lateralised**, same in mix 001-030 / 031-060: 0.766 / 0.761).

**Full filter, unknown start**
| Variant | Acc | Acc up to flip | Sw-F1 | false/trial | Hard / gated SI-SDRi |
|---|---|---|---|---|---|
| switch_tse filter [baseline] | 50.7 % | 57.3 % | 0.074 | 0.3 | -0.24 / +0.25 dB |
| SAGE-switch + unc. + soft gate, side-free evidence | 51.5 % | 57.4 % | 0.051 | 0.2 | +0.38 / +0.42 dB |
| [lateralised] switch_tse hazard + alpha | 67.7 % | 71.9 % | 0.503 | 4.1 | +1.92 / +2.35 dB |
| [lateralised] SAGE-switch + unc. + soft gate + alpha | 65.6 % | 70.9 % | **0.530** | **1.9** | +1.21 / +2.22 dB |
| window sign of alpha, no filter | 67.9 % | – | 0.265 | 18.0 | +2.68 / – |

## Conclusions
- Side-free polarity is NOT fixed: three matchers (NODE_V2, two ridge-decoder settings) stay at AUC ~0.53-0.55 on new stimuli,
  so with side-free evidence the pipeline stays at ~51 % memory accuracy whatever the switch detector does.
- The only strong cue is lateralisation (alpha, SAGE's own L/R bias). It lifts accuracy to ~66-68 % and gated SI-SDRi to ~+2.2 dB,
  but it is the confound to avoid: mirroring the EEG flips it (AUC 0.25), and zeroing 9 frontal/EOG channels drops it to 0.63.
- Even with alpha, SAGE-switch gives fewer false switches (1.9 vs 4.1) and a higher Sw-F1, but not higher accuracy or SI-SDRi than
  the plain hazard, and the filter does not beat the raw sign of alpha on accuracy.
- Switch detector: also relies partly on frontal channels (F1 0.70 -> 0.41 without them); labels may be button presses.
- Not done: stage-3 end-to-end fine-tune, closed loop with the generator. Seed 0 of the earlier 1-detector run is in `old_v1/`.

## Leave-subjects-out test (`loso.py`, `results/loso.json`): new listeners AND new stimuli
6 folds x 3 held-out subjects, one detector seed per fold, threshold tuned on the 15 seen subjects' val listens. Test = held-out
subjects' test stimuli. "Seen" = the 3-seed ensemble of the main protocol on the same listens (threshold tuned on those
listens, which favours it). NODE_V2 is not unseen for these subjects, so it is not compared.
| | Unseen subjects | Seen subjects (same listens) |
|---|---|---|
| Switch AUC (0-3 s) | 0.756 | 0.815 |
| Event F1 | 0.637 | 0.727 |
| alpha ear AUC (lateralised) | **0.646** | 0.755 |
Per subject (unseen): switch AUC 0.60-0.88 (all above chance); alpha ear AUC 0.15-0.99 -- S10 0.15 and S5 0.30 are *inverted*,
S8 0.99, i.e. the left/right readout does not transfer reliably between listeners. Fold-level ear AUC: 0.63 0.74 0.67 0.45 0.60 0.78.

## Full model, closed loop with switch_tse's real extractor (no oracle) — `tse/sage_loop.py`, `results/closed_loop/sage_switch_full.md`
144 test listens, 870 segments, mixture 0.08 dB. Generator + refiner = switch_tse's trained weights (not retrained); detector (3 seeds) and
filter/gate trained/fitted here. Baseline = switch_tse's own closed loop (`results/switch_tse/v2/test_loop_memgen_best_dacmem_refiner.md`).
| Output | switch_tse (baseline) SI-SDRi | SAGE-switch full model SI-SDRi |
|---|---|---|
| hard | -8.15 | -8.15 |
| gated | -0.12 | -0.12 |
| hard + refiner | -5.40 | -5.37 |
| gated + refiner | -1.59 | -1.57 |
Memory accuracy 49.6 % -> 49.7 %, Sw-F1 0.082 -> 0.066, switches/trial 1.3 -> 1.2 (true 5.1). No end-to-end gain: the talker identity evidence is the limit.
