# NeuroCodec for dynamic attention switching

A NeuroCodec-style EEG-guided target-speaker extractor (poster: *Fusion of Speech and EEG Signals
to Understand Neural Speech Tracking*), adapted to our dataset, where the listener's attention
**switches between the two talkers inside a trial** instead of staying on one of them.

```
mixture ──▶ [frozen DAC encoder] ──▶ Z_mix ─────────────────────────────┐
                                                                        ▼
EEG ──▶ BN ▶ temporal filter bank ▶ Cheby GCN (learnable A) ▶ conv ▶ bi-Mamba ─▶ E
              │                                                         │
              └─▶ attended-ear head (50 Hz)  ───── posterior ───────────┘
                                                                        ▼
                                              [CM-S3 block × 4] ──▶ Z_tgt
   CM-S3 = LN ▶ banded cross-attn (audio=Q, EEG=K/V) ▶ +res ▶ LN ▶ Mamba ▶ +res

Z_tgt ──▶ [RVQ, 9 codebooks] ──▶ [frozen DAC decoder] ──▶ attended speech
```

## Pipeline

```bash
cd src/neurocodec                 # every script is run from here
PY=../../.venv/bin/python

$PY check_dataset.py S1           # mapping + EEG/audio alignment gate (must say OK)
$PY prepare_data.py               # build cache/neurocodec (~30 s, all subjects)
$PY aad_baseline.py               # classical linear AAD baseline (CPU, ~5 min)
$PY pretrain_eeg.py               # stage 0: EEG encoder + attended-ear head alone
$PY train.py                      # stages 1-3: full model, EEG encoder fine-tuned
$PY evaluate.py --split test      # metrics, stable vs switch windows
$PY infer.py S1 0 5               # whole-trial outputs: wav + figure per trial
```

| File | Role |
|---|---|
| `config.py` | every setting: paths, labels, windows, model size, phases, splits |
| `dataset_io.py` | `.mat` loader, StimList → audio mapping, 179/184 timeline, EEG preprocessing |
| `check_dataset.py` | dataset inspection and the alignment gate |
| `prepare_data.py` | builds `cache/neurocodec` |
| `data.py` | windowed `Dataset`, stimulus-disjoint splits, switch over-sampling |
| `model.py` | selective scan, Mamba, GCN, EEG encoder, CM-S3, NeuroCodec, checkpoint loading |
| `codec.py` | frozen DAC wrapper + mel / SI-SDR / STOI / state losses |
| `aad_baseline.py` | linear backward-model AAD (no deep net) |
| `pretrain_eeg.py` | EEG encoder pretraining on the attention timeline |
| `train.py` | multi-phase training with resumable checkpoints |
| `evaluate.py` | test metrics, stable-vs-switch breakdown, SI-SDR vs time since switch |
| `infer.py` | sliding-window inference over whole trials → wavs, figures, metrics |

## The dataset

`dataset/eeg/S<n>/S<n>.mat` holds `EEG_new.data` with shape **(62 channels, 7680 samples,
60 trials)** at 128 Hz, plus `EEG_new.event` rows `[type, latency, urevent, duration, epoch]`.

* **The channel and trial axes are easy to swap**: StimList has 62 rows and there are 60 trials.
  The earlier loader guessed the layout from the shapes and read it as 62 trials × 60 channels.
  The swapped array still looks like valid EEG (1/f spectrum, plausible amplitudes), but has nothing
  to do with the audio, and that was the whole "EEG is not time-locked" blocker. `dataset_io.py`
  now asserts the layout, and `check_dataset.py` gates on stimulus tracking: a decoder must match
  the correct trial's envelope better than a mismatched trial's (S1: r = 0.047 vs 0.002, correct
  in 90% of trials).
* **Trigger → audio**: each trial starts with a stimulus trigger (11–70), which is the StimList
  `Trigger`; its `MixFile` `mix_NNN.wav` is `dataset/audio/mixed_NNN.wav`. StimList rows 1–2
  (triggers 71/72, `mix_100`/`mix_200`) were never presented. **S8–S11 heard 30 stimuli twice**
  instead of 60 once; the trigger still identifies the stimulus.
* **179 / 184**: each marks an attention switch, to the **left** (179) or **right** (184) ear,
  and holds until the next marker. The stimuli are dichotic, so the stereo channels of `mixed_NNN`
  *are* the two talkers and the target is simply the left or right channel; `EarCondition` says
  which gender is on which side. The first marker comes 1–3 s into a trial and is assumed to hold
  from t = 0.
* 18 subjects × 60 trials, 3–12 switches per trial, ~3% of samples with no known attention.

Splits are by StimList `TrialID`, so a stimulus never appears in two splits: val = 8 stimuli,
test = 8 stimuli (× all subjects), train = the remaining 44. Set `HOLDOUT_SUBJECTS` for a
cross-subject test.

## What changed from the poster model for switching attention

1. **EEG encoder pretrained on the attention timeline, then fine-tuned.** The reference model is
   trained on a static target, so nothing in it has to know *when* attention moved. Here the EEG
   branch has a frame-wise attended-ear head supervised at 50 Hz by the 179/184 timeline.
   `pretrain_eeg.py` trains encoder + head alone, and `train.py` starts from those weights and
   fine-tunes them at `EEG_LR_SCALE` (0.3) × the learning rate, while the head's CE stays in the loss.
2. **62 electrodes**, Chebyshev GCN with a learnable adjacency (re-sized from the reference's 128),
   behind a learnable per-electrode temporal filter bank (4 scales).
3. **Per-subject FiLM + electrode gain**, zero-initialised; unseen subjects use the mean embedding.
4. **Band-limited cross-attention** (`ATTN_WINDOW_S = 1.0`): each audio frame attends only to EEG
   within ±1 s, so conditioning stays time-local across a switch instead of averaging both sides.
5. **Short EEG receptive field** (dilations 1/2/4, ~1 s) plus a bidirectional selective SSM.
6. **Cross-faded targets** (50 ms) at switches, **switch over-sampling** (40% of training windows),
   and windows with <80% known attention are dropped.

The Mamba block re-implements the selective SSM of `groupmamba.py` / `ss2d.py` / `csms6s.py` in
1-D pure PyTorch; their 2-D four-direction scans do not apply to audio/EEG sequences, and
`mamba-ssm`'s CUDA kernel is used automatically when installed. `tfgridnet.py` is not used.

## Training phases

| Stage | Script | Epochs | Trains | Loss |
|---|---|---|---|---|
| 0 | `pretrain_eeg.py` | 20 | EEG encoder + head | attended-ear CE |
| 1 `latent` | `train.py` | 10 | NeuroCodec | latent L1 + 0.5 × attended-ear CE |
| 2 `mel_rampup` | `train.py` | 8 | NeuroCodec | + mel L1 and −SI-SDR, both ramped in |
| 3 `mel_hold` | `train.py` | 12 | NeuroCodec | latent + mel + 0.05 × −SI-SDR + 0.2 × CE |
| 4 `disc_pretrain` | `train.py` | 3 | discriminator only | LSGAN discriminator loss |
| 5 `adv_rampup` | `train.py` | 5 | both | + adversarial (0.1) and feature matching (0.2), ramped in |
| 6 `adv_converge` | `train.py` | ≤ 12 | both | full loss; early stop after 6 epochs without gain |

The discriminator is DAC's MPD (periods 2/3/5/7/11) + multi-band multi-resolution complex-STFT
discriminator (2048/1024/512) behind DC-offset removal and peak normalisation, i.e. the poster's
MPD / MBMSD block. DAC publishes no discriminator weights, so it is trained from scratch (stage 4)
on random 1 s crops. Validation uses 480 windows spread evenly over all 18 subjects.

After every epoch the validation trials in `PROGRESS_TRIALS` (S8, S1) are reconstructed into
`results/neurocodec/progress/` (`<trial>_eNNN_extracted.wav` + `.png`, and `progress.csv`).

## Checkpoints (`checkpoints/neurocodec/`)

| File | Content |
|---|---|
| `eeg_encoder_pretrained.pt` | stage 0 EEG encoder (best 4 s window accuracy on val) |
| `last.pt` | full training state (model, discriminator, both optimisers, LR schedule, history) every 250 steps and every epoch; `train.py` resumes from it |
| `best.pt` | best `val/si_sdr_i`, loaded by `evaluate.py` / `infer.py` by default |
| `phase_<n>_<name>_best.pt` | best within each phase |
| `epoch###.pt` | last 5 epoch snapshots |
| `history.json` / `.csv` | per-epoch train and val metrics |

```bash
$PY train.py --resume ../../checkpoints/neurocodec/epoch010.pt
$PY train.py --fresh
$PY infer.py S3 --ckpt ../../checkpoints/neurocodec/phase_0_latent_best.pt
```

Outputs go to `results/neurocodec/`: `<subj>_trialNNN_{extracted,reference_attended,mixture}.wav`,
a figure per trial (spectrogram, true attended ear vs the model's posterior, SI-SDR per window),
and `eval_<split>.json`.

## Reading the numbers

* **The codec ceiling is not +∞.** Re-synthesising the clean attended talker through DAC gives a
  finite SI-SDR (`evaluate.py` prints it); compare against that. At initialisation the model is
  the identity (zero-initialised head), i.e. it outputs the DAC resynthesis of the mixture.
* **SI-SDRi** (improvement over the mixture) is the headline number. Around 0 dB means the model
  outputs the mixture; it can only beat that by deciding *which* talker is attended.
* **`state_acc`** is the attended-ear accuracy of the EEG head, against a ~0.50 majority baseline.
* **stable vs with-switch windows**, and SI-SDR vs time since the last switch, show how fast the
  model re-locks after a switch: the quantity a static-attention model cannot define.

## Results (run 2, `best.pt` = epoch 33)

Test split: 8 unseen stimuli × 18 subjects, 2000 windows of 4 s. "Identity" is the epoch-0 model
(codec resynthesis of the mixture, no EEG effect). Codec ceiling (clean attended talker through
DAC): 6.25 dB. Linear AAD baseline: 52.8% at 4 s.

| | SI-SDRi | STOI | ESTOI | att − ignored | picks att. | picks att., attend **right** |
|---|---|---|---|---|---|---|
| identity | −2.74 | 0.602 | 0.444 | −0.08 dB | 49.9% | 24.5% |
| run 1 best | −2.56 | 0.602 | 0.448 | +3.41 dB | 63.8% | 53.5% |
| run 2, epoch 26 (no GAN) | −1.80 | **0.615** | **0.461** | +3.44 dB | 63.4% | 48.7% |
| **run 2, epoch 33 (`best.pt`)** | **−1.72** | 0.614 | 0.460 | +4.03 dB | **65.0%** | 54.4% |
| run 2, epoch 43 (full GAN) | −2.08 | 0.604 | 0.453 | **+4.27 dB** | 64.7% | **57.1%** |

* The left channel is ~3 dB louder on average (+4.7 dB in "Left male" stimuli), so the mixture is
  already close to the target when left is attended. The **attend-right** column is the honest
  measure of extraction: there the identity model is at 24.5% and `best.pt` at 54.4%, with
  SI-SDRi −0.50 dB against −2.15 dB for identity.
* The SI-SDR loss (stages 2–3) is what moved SI-SDRi: −2.56 → −1.80 dB. The adversarial stages
  added +0.08 dB at their first epoch and then cost 0.36 dB by convergence, while the attended
  margin kept growing (+4.27 dB) - they help selection, not sample-level fidelity.
* Without S4: SI-SDRi −1.67 dB, 66.4% picks attended. S4 has no decodable attention signal (its
  EEG-only accuracy is 0.497, unchanged by shifting its labels by up to ±6 s).
* Best subjects: S8 (−0.23 dB, 81.6%), S12 (−0.31 dB, 77.9%). Run 1 results are kept in
  `results/neurocodec/run1/` and `checkpoints/neurocodec/run1/`.

## Requirements

The project `.venv` (torch 2.5.1+cu121, `descript-audio-codec`, `torchaudio`, `pystoi`,
`soundfile`, `scipy`, `pandas`, `openpyxl`, `matplotlib`). Peak GPU memory ≈ 12.6 GB at
`BATCH_SIZE = 8` in the mel phases (the frozen decoder is back-propagated through).
