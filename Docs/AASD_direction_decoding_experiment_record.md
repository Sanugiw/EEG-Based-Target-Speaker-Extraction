# AASD direction decoding experiment record

Updated 15 December 2026

## Current result

The task is to predict whether a listener is attending **left or right from EEG alone**. The current model can use past EEG and emits its first answer after two seconds. Updates are required at least every two seconds, with one-second updates preferred. Target speaker extraction is outside this benchmark.

| Evaluation | Mean participant accuracy for the retained model | Model |
|---|---:|---|
| Continuous one-second updates | **75.17%** | NODE_V2 with a trailing half-second average of ear scores |
| Continuous two-second updates | **74.93%** | Same NODE_V2 decoder, evaluated every two seconds |
| Independent two-second windows within stable attention segments | **66.33%** | Two-scale pooling with distillation |

The table uses held-out mixtures. On five reconstructed **80/10/10 trial splits**, the same trailing **0.5-second average of ear scores** reached **74.74% scored every second** and **74.82% scored every two seconds**. The earlier endpoint comparison reached **68.60%** and **68.99%** under that trial protocol. The AASD paper reports **71.23%** for two-second windows. It specifies the split ratio and grouping, and these experiments use separately generated trial IDs and earlier EEG history. [AASD dataset paper](AASD-Dataset.pdf) · [Trial-split results](../results/direction_aad/node_endpoint_blend_5fold_seed42/summary.json) · [Latest held-out-mixture results](../results/direction_aad/node_v2_unseen_mixtures_5fold_seed42/summary.json)

The matched adapter ablation reached **72.44%** at two-second scoring with **55,388 parameters**, a decrease of **2.49 percentage points**. The version with the adapter remains the accuracy reference. [Participant adapter ablation](#participant-adapter-ablation)

## Starting point in NODE_V2

NODE_V2 originally supported EEG-guided target speaker extraction. It reused a learned **62 × 62 channel adapter per participant** from Encoder_NODE. Its design offered a fast EEG time branch, a slower switch branch, an EEG–speech matcher, and a tracker. The original side-blind design identified which candidate talker matched the EEG. The later **side-aware `convside_fs`** variant added a direct left/right ear head using signed band-power differences between mirrored electrode pairs and a GRU. [NODE_V2 architecture and variants](../src/NODE_V2/README.md) · [Encoder_NODE adapter](../src/Encoder_NODE/model.py)

The historical **66.9%** was balanced accuracy for the **full side-aware gate**, combining the ear score, speech matching, and the tracker. The EEG-only ear head reached **72.5% balanced accuracy**, averaged across three seeds with trial history. Its score pooled two seconds of logits from a recurrent model that had already processed earlier EEG. In a later check using the same checkpoint and 3,323 validation windows, carrying the history gave **71.95% accuracy**. Resetting the model for every two-second window gave **61.93%**. [Historical comparison, section F](../results/NODE_V2/comparison.md) · [NODE_V2 evaluation code](../src/NODE_V2/evaluate.py)

## Changes and results in order

| Experiment | Change | Result and decision |
|---|---|---|
| **EEG-only pooling versus GRU** | Built an independent two-second classifier with a compact multi-resolution waveform CNN and signed left/right band-power features. Compared mean and variance pooling with a GRU reset for every window. | On the first split, balanced accuracy was **64.50%** with pooling and **64.77%** with the GRU. The **0.27-point** gap gave little reason to favor recurrence on independent windows. [Run](../results/direction_aad/paired_seed42/summary.json) |
| **Participant input calibration and two spectral scales** | Added training-only per-participant channel scaling as one option. The two-scale option measures left/right differences over the full window and each one-second half. | The first split favored two-scale features on test at **65.14% mean participant accuracy** versus **64.07%** for pooling alone. Validation favored the baseline. The combined option improved right-side recall at the cost of left-side recall. [Four-way comparison](../results/direction_aad/factorial_2s_seed42/summary.json) |
| **Five-fold stimulus-grouped benchmark** | Put every recording of a given mixture in the same split and compared models on identical windows. Each fold used 40 training, 8 validation, and 12 test mixtures. | **Two-scale pooling 65.64%**, plain pooling **64.00%**, paper-style Transformer **62.78%**, and covariance classifier **59.20%**. Two-scale won four of five folds. Its paired gain over plain pooling was **+1.64 points** with a 95% bootstrap interval of **+0.49 to +2.78 points**. This made two-scale pooling the shared backbone for later runs. [Results](../results/direction_aad/grouped_5fold_seed42/summary.json) · [Fold manifest](../results/direction_aad/grouped_5fold_seed42/manifest.json) |
| **Participant-specific output heads** | Froze the two-scale backbone and compared the shared head, an individual bias, and an individual regularized linear adjustment. | **65.64% shared**, **65.62% bias**, and **65.54% linear**. The linear head increased right-side recall while reducing left-side recall. The shared head remained the best overall. [Results](../results/direction_aad/personalized_grouped_5fold_seed42/summary.json) |
| **Random crops and balanced sampling** | Sampled different valid two-second offsets within training segments. The balanced option gave each participant and direction a similar number of examples per epoch. The evaluation windows and the training-example budget per epoch stayed fixed. | **66.03% random crops**, **65.32% balancing**, and **66.20% both**, versus **65.64%** for the fixed-window baseline. The combined gain was **+0.56 points**, with a paired interval of **−0.43 to +1.60**. Balanced sampling alone raised right recall but reduced left recall. The combined recipe became the later training baseline. [Results](../results/direction_aad/sampling_grouped_5fold_seed42/summary.json) |
| **History teacher, distillation, and forecasting** | Added a GRU correction over the current two-second embedding and up to three earlier completed two-second blocks. The strict student learned from the teacher’s soft predictions. The forecasting arm predicted the second half’s signed band powers from the first half. | On independent windows, **66.20% baseline**, **66.05% forecast only**, **66.33% distillation only**, and **65.97% both**. The distilled gain was **+0.14 points**, with a paired interval of **−0.55 to +0.88**. The teacher itself reached **71.87%** with history on the original stable-window scoring mask. [Results](../results/direction_aad/teacher_forecast_5fold_seed42/summary.json) |
| **Continuous replay including switches** | Emitted decisions on a fixed clock after the first two seconds and scored the direction at the final EEG sample before each update. Predictions before an available label were emitted and excluded from accuracy. | The history teacher reached **65.58%** across **31,506 labeled two-second updates**, and **64.94%** across **62,101 labeled one-second updates**. On the two-second schedule it reached **71.74%** where the label stayed stable and **37.71%** where the input contained a direction change. This exposed the main weakness hidden by stable-window scoring. [Replay report](../results/direction_aad/teacher_forecast_5fold_seed42/cadence_replay.json) |
| **Endpoint labels and optional switch loss** | Trained the history decoder on all labeled one-second updates, including windows spanning a switch. Added a separate representation of the latest second in both retrained arms. One arm also learned whether a switch occurred in the preceding second. | **68.29%** at one second with endpoint training and **68.21%** with the added switch loss. The auxiliary head improved the first two seconds after a switch by **0.83 points**, with essentially unchanged overall accuracy. At two-second updates, the endpoint model reached **68.72%**. [Results](../results/direction_aad/endpoint_switch_5fold_seed42/summary.json) |
| **Confidence rule and switch cue** | Replayed the frozen endpoint checkpoints. Strong evidence switches immediately, while weak evidence needs a second consistent update. The switch cue from the separately trained auxiliary head can confirm a weaker change earlier. Selected thresholds on validation mixtures. | **68.68%** at one second with confidence alone and **69.17%** with the cue. The cue reduced false switches from **10.41 to 5.31 per trial** and raised two-second accuracy to **69.30%**. Accuracy in the first two seconds after a true switch fell from **62.80% to 60.35%**. [Results](../results/direction_aad/confidence_switch_5fold_seed42/summary.json) |
| **Learned weight for recent EEG** | Froze the existing models and trained a one-second direction score. Compared a fixed blend with a sigmoid gate that used confidence, disagreement, and the switch cue. Repeated the comparison after adding mirrored-electrode band powers to the recent branch. | The gate assigned about **0.67%** weight to the new score in both runs. The highest two-second score was **69.35%**, a **0.05-point** change over the confidence rule with a paired 95% interval of **−0.07 to +0.17 points**. Neither gate improved switch recall, so the confidence rule remains the reference. [Waveform results](../results/direction_aad/recent_gate_5fold_seed42/summary.json) · [Band-power results](../results/direction_aad/recent_gate_bandpower_5fold_seed42/summary.json) |

Unless marked otherwise, the modern scores in the table are **mean participant accuracy**, averaging each participant’s accuracy equally. Balanced accuracy gives left and right recall equal weight. The first two experiments were single-split pilots. The later matched comparisons use 18 known participants, unseen mixtures within each fold, and one training seed. [Benchmark manifest](../results/direction_aad/grouped_5fold_seed42/manifest.json)

## EEG-only decoder architectures

### NODE_V2 ear decoder

The current decoder scales 62-channel EEG at 128 Hz with training-fold channel statistics. The waveform branch applies a learned **62 × 62 adapter per participant**, followed by causal multi-scale convolutions and a fast GRU with **64 features per frame**. The band-power branch uses the same scaled EEG to compute signed left/right power differences across **27 mirrored electrode pairs** and feeds them to a **32-feature GRU**. The ear head reads both branches and emits one signed direction score at **64 Hz**. The decision averages the latest **32 scores** and uses the sign to choose left or right. The first output is at two seconds, then one output is emitted every second. The GRUs carry the earlier EEG history. [Presentation diagram](NODE_V2_half_second_ear_decoder.png) · [EEG-only decoder](../src/direction_aad/node_v2_trial.py)

The checkpoint contains **124,580 trainable parameters** across 18 participants. Its shared network has **55,388 parameters**, and each participant adapter adds **3,844**. A single listener's prediction uses **59,232 parameters**. The half-second average adds zero parameters. The repo's EEG Transformer baseline has **538,242 parameters** across four encoder layers with eight heads and an embedding width of 128. [NODE_V2 components](../src/NODE_V2/model.py) · [EEG Transformer](../src/transfomer_model/transformer_model.py) · [Transformer configuration](../src/transfomer_model/config.py)

### Earlier two-scale endpoint decoder

```text
Latest 2 s EEG -> frozen two-scale encoder -> current features -> shared left/right score
Earlier 2 s blocks plus current features -> GRU -> history features
Latest 1 s EEG -> frozen waveform branch -> learned projection -> recent features

History features + recent features -> learned correction to the shared left/right score
History features + recent features -> optional switch head during training
```

The shared EEG backbone receives 62 channels sampled at 128 Hz. The spectral branch uses theta, alpha, and beta band powers and mirrored electrode pairs. The waveform branch uses several temporal filter lengths and pools features by their mean and variance. The endpoint experiment reuses the frozen backbone and warm-starts the recurrent history head from the earlier teacher. Both endpoint arms use the same latest-second feature and masking rules. Their head-to-head comparison isolates the switch loss. Compared with the previous history model, the gain includes **both endpoint labels and the new latest-second feature**. [Two-scale backbone](../src/direction_aad/train.py) · [Endpoint decoder](../src/direction_aad/endpoint_switch.py)

If attention changes from left to right at **5.5 seconds**, the update at **6 seconds** is trained as **right** even though the latest two-second input contains both directions. The auxiliary head also gets a positive label for a switch in the preceding second. Repeated keypresses marking the same side are excluded from switch targets. The direction head produces the live decision in both variants. [Target definitions](../src/direction_aad/endpoint_switch.py)

## Continuous results and open limitations

| Model at one-second updates | Mean participant accuracy | First 2 s after a switch | Switch F1 | Median absolute switch timing error | False switches per trial |
|---|---:|---:|---:|---:|---:|
| Previous history model | 64.93% | 37.42% | 0.267 | 1.03 s | 9.58 |
| Endpoint trained | 68.29% | 62.80% | 0.380 | **0.76 s** | 10.41 |
| Endpoint trained with switch loss | 68.21% | **63.63%** | 0.380 | 0.77 s | 10.64 |
| Endpoint with confidence rule | 68.68% | 59.31% | 0.407 | 0.85 s | 6.29 |
| **Endpoint with confidence rule and switch cue** | **69.17%** | 60.35% | **0.431** | 0.77 s | **5.31** |

Switch metrics match predicted flips to annotated changes to the same side within **±2 seconds**. The timing error is computed over matched events. The endpoint model gained **3.35 points** in mean participant accuracy over the previous history model, with a paired 95% interval of **+1.78 to +4.92 points**. Accuracy well away from keypresses fell from **72.78% to 70.71% balanced**, and false switches increased. This makes the trade-off between quicker updates and stable decisions visible. [Continuous results](../results/direction_aad/endpoint_switch_5fold_seed42/summary.json)

The confidence rule with the switch cue gained **0.88 points** over the raw endpoint scores at one-second updates, with a paired 95% interval of **+0.31 to +1.40 points**. Median absolute timing error among matched switches moved from **0.76 to 0.77 seconds**. Event recall fell from **71.5% to 56.2%**. The rule made fewer false changes and also missed more real switches. [Decision-rule comparison](../results/direction_aad/confidence_switch_5fold_seed42/summary.json)

Zeroing 16 frontal and frontotemporal channels at inference lowered endpoint accuracy from **68.29% to 52.15%**. The existing checkpoints were trained with the channels present. This sensitivity check leaves the contribution of attention, gaze, and button-press activity unresolved. The current numbers come from offline replay of the released preprocessed EEG. Live acquisition, preprocessing latency, and a passive-button control remain unverified. [Frontal-channel sensitivity check](../results/direction_aad/endpoint_switch_5fold_seed42/frontal_ablation.json)

### Recent EEG gate

The two runs used the same **62,101 labeled one-second updates** across all five held-out folds and reproduced the reference predictions exactly. The recent head and gate were fitted on training mixtures. Validation mixtures selected the blend weight and confidence margins under the reference's false-switch budget. The endpoint direction score already uses a feature from the latest second.

| Decision rule | 1 s accuracy | 2 s accuracy | Switch recall at 1 s | False switches per trial at 1 s |
|---|---:|---:|---:|---:|
| Confidence rule and switch cue | 69.17% | 69.30% | 56.21% | 5.31 |
| Fixed blend, waveform | 69.07% | 69.17% | 55.59% | 5.18 |
| Learned gate, waveform | 69.17% | 69.35% | 56.05% | 5.26 |
| Fixed blend, waveform and band power | 69.16% | 69.34% | 55.28% | 5.11 |
| Learned gate, waveform and band power | 69.15% | 69.33% | 55.45% | 5.19 |

Two-second accuracy scores every other one-second output. The largest reduction in false switches came from the fixed band-power blend, with a drop of **0.20 per trial** and a **0.93-point** drop in real-switch recall. [Gate implementation](../src/direction_aad/recent_gate.py)

### Trial-level comparison with the AASD paper

Five seeded splits each assigned **48 training, six validation, and six test trials per participant**. Test trials were disjoint across folds, and all test mixtures also appeared in training recordings. Each fold retrained the backbone and readouts and selected confidence thresholds on the validation trials. The run scored **31,017 labeled one-second updates** and **15,736 labeled two-second updates** from **540 test trials**.

| Decoder and input history | Mean participant accuracy scored every 1 s | Mean participant accuracy scored every 2 s | Pooled accuracy scored every 2 s |
|---|---:|---:|---:|
| Raw endpoint, with history | 67.63% | 67.72% | 67.78% |
| Confidence rule and switch cue, with history | **68.60%** | **68.99%** | **69.05%** |
| Same endpoint weights with history reset for each window | 63.61% | 63.21% | 63.35% |

The streaming rule emitted every second in both evaluations. The independent-window row resets the EEG history and decision state for every prediction. Resetting the decision state leaves the raw endpoint score for that window. All three rows use the same endpoint labels. [Fold manifest](../results/direction_aad/trial_split_5fold_seed42/manifest.json) · [Full results](../results/direction_aad/trial_split_5fold_seed42/summary.json) · [Training and evaluation code](../src/direction_aad/trial_split.py)

### NODE_V2 score fusion and shorter averaging

Replayed NODE_V2 and the direction and switch checkpoints from the five trial-level folds. All approaches used the same **31,017 one-second decisions**, with **15,736** selected at two-second scoring. Both reference predictions reproduced exactly. The validation trials selected blend weights, cue thresholds, and adaptive window lengths. Selection maximized two-second accuracy under a validation budget of the NODE_V2 reference plus **0.25 false switches per trial** at one-second updates.

| Decision method | Accuracy scored every 1 s | Accuracy scored every 2 s | Accuracy in first 2 s after a real switch, scored every 2 s | False switches per trial at 1 s |
|---|---:|---:|---:|---:|
| Previous endpoint with confidence and switch cue | 68.60% | 68.99% | 63.36% | 5.80 |
| NODE_V2, trailing 2 s average | 70.50% | 70.47% | 44.77% | 4.08 |
| Fixed blend | 71.30% | 71.15% | 46.50% | 4.13 |
| Switch-aware blend | 72.08% | 71.92% | 52.75% | 4.35 |
| NODE_V2, trailing 1 s average | 73.38% | 73.39% | 61.29% | 4.15 |
| Adaptive NODE_V2 average with the switch cue | 73.80% | 73.81% | 65.39% | **4.03** |
| **NODE_V2, trailing 0.5 s average** | **74.74%** | **74.82%** | **69.96%** | 4.39 |

The trailing half-second average improved two-second accuracy by **4.35 points** over NODE_V2's two-second average, with a paired 95% interval of **+2.91 to +5.91 points**. At one-second updates, real switch recall rose from **54.71% to 75.33%**. The recurrent encoder still processes past EEG and emits a decision every second after the first two seconds. [Full results](../results/direction_aad/node_endpoint_blend_5fold_seed42/summary.json) · [Replay code](../src/direction_aad/node_endpoint_blend.py)

### Unseen-mixture generalization and leakage audit

Retrained NODE_V2 from scratch on five folds that held out entire mixtures. The audit verified distinct EEG recordings, zero overlap in named train/test source clips on the mixture folds, and exact reproduction of the saved channel scales from training trials alone. In the earlier random trial split, **540 of 540** test trials reused a training mixture and **107** reused a mixture from a training trial of the same participant. The new result covers unseen audio clips for the same 18 listeners. [Leakage audit](../results/direction_aad/node_v2_unseen_mixtures_5fold_seed42/leakage_audit.json)

| Matched two-second scoring | NODE_V2 with 2 s score average | NODE_V2 with 0.5 s score average |
|---|---:|---:|
| All 31,506 labeled decisions | 70.80% | **74.93%** |
| Near keypresses | 68.38% | **76.12%** |
| Away from keypresses | **74.17%** | 72.64% |
| First 2 s after a marked switch | 45.39% | **69.50%** |

The overall paired gain was **4.13 points** with a 95% interval of **+2.71 to +5.77 points**. The away-from-keypress mask requires no press in the latest two seconds or the two seconds on either side of that interval. The paired difference on this subset was **−1.53 points** with a 95% interval of **−2.72 to −0.54 points**. Zeroing five frontal channels at inference gave **74.16%** overall. This sensitivity check and the performance split by keypress proximity leave the contribution of motor and eye activity unresolved. [Unseen-mixture results](../results/direction_aad/node_v2_unseen_mixtures_5fold_seed42/summary.json) · [Retraining code](../src/direction_aad/node_v2_unseen_mixtures.py)

On one real held-out trial, seven early outputs matched when later decoder inputs were removed or zeroed. The authors' public preprocessing script calls EEGLAB's FIR filter with the default zero-phase setting. That preprocessing can move information backward in time within the released signals before the decoder receives them. The local released files provide no filter history for verification, and the workspace has no raw recordings or passive-keypress controls for a live-causal rerun. [Authors' preprocessing script](https://github.com/XXuefeii/AASD-Processing/blob/main/src/AASD_processing.m) · [EEGLAB FIR filtering documentation](https://eeglab.org/others/Firfilt_FAQ.html)

### Participant adapter ablation

Retrained NODE_V2 on the same five unseen-mixture folds with the scaled EEG fed directly into the waveform CNN. The shared initialization, training-only channel scales, training schedule, validation checkpoint criterion, evaluation cadence, and test decisions matched the adapter run. The band-power branch uses the same architecture in both runs.

| NODE_V2 variant | Trainable parameters | Accuracy scored every 1 s | Accuracy scored every 2 s |
|---|---:|---:|---:|
| Participant adapter, trailing 0.5 s score average | 124,580 | 75.17% | 74.93% |
| Shared model, trailing 0.5 s score average | 55,388 | 72.46% | 72.44% |
| Participant adapter, trailing 2 s score average | 124,580 | 71.19% | 70.80% |
| Shared model, trailing 2 s score average | 55,388 | 68.99% | 68.85% |

Removing the adapter reduced the half-second model's accuracy by **2.49 percentage points** on the **31,506** matched two-second decisions. The paired 95% interval for the change was **−5.92 to −0.07 points**. Accuracy went from **76.12% to 73.20%** near keypresses and from **72.64% to 71.74%** away from them. The away-from-keypress paired interval spans zero.

At one-second scoring, switch recall fell from **75.68% to 70.27%**, and false switches increased from **4.61 to 4.99 per trial**. At two-second scoring, accuracy in the first two seconds after a marked switch fell from **69.50% to 65.15%**. Each comparison uses the same 18 listeners and held-out speech mixtures. [Adapter ablation results](../results/direction_aad/node_v2_no_adapter_5fold_seed42/summary.json) · [Run settings](../results/direction_aad/node_v2_no_adapter_5fold_seed42/manifest.json) · [Training log](../results/direction_aad/node_v2_no_adapter_5fold_seed42.log)

Rerun the ablation from the project root using the saved mixture folds and completed adapter model. The command writes a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.node_v2_unseen_mixtures \
  --grouped results/direction_aad/grouped_5fold_seed42 \
  --baseline results/direction_aad/confidence_switch_5fold_seed42 \
  --ablate-adapter-against results/direction_aad/node_v2_unseen_mixtures_5fold_seed42 \
  --out results/direction_aad/node_v2_no_adapter_replay
```

## Reusing the work

- Use the NODE_V2 half-second score average as the reference for continuous comparisons. Keep the original annotation times and matched decision points, and include performance away from keypresses.
- Keep the independent-window benchmark for questions about **how much can be decoded from exactly two seconds of EEG**. State history length and output interval separately for streaming runs.
- Supervised contrastive training, phase features, and training with frontal channels excluded remain candidates for this pipeline.

To reproduce the endpoint comparison from the project root using the saved teacher and sampling checkpoints, run the following command. It writes new results to a separate folder.

```bash
PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.endpoint_switch \
  --teacher-run results/direction_aad/teacher_forecast_5fold_seed42 \
  --out results/direction_aad/endpoint_switch_replay
```

[Training code](../src/direction_aad/endpoint_switch.py) · [Original run settings](../results/direction_aad/endpoint_switch_5fold_seed42/manifest.json) · [Training log](../results/direction_aad/endpoint_switch_5fold_seed42.log)

To reproduce the recent-EEG gate experiment, run the following command. Add `--recent-bandpower` and use a separate output folder for the band-power variant.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.recent_gate \
  --confidence-run results/direction_aad/confidence_switch_5fold_seed42 \
  --out results/direction_aad/recent_gate_replay
```
