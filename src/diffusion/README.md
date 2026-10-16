# DiffSpEx on short windows: diffusion-based target speaker extraction

This folder implements **DiffSpEx** (Nguyen et al., *Conditional Diffusion Model for Target Speaker
Extraction*, arXiv 2310.04791) on our dataset and evaluates it on **2 s windows whose target talker
alternates between left and right**. The question it answers: if the extractor is told which talker
to extract for each short window, how often does it extract the right one, and how well?

```
                 ECAPA-TDNN (frozen) on clean enrollment audio of the target talker
                                   │ e_ts ∈ R^192
mixture y = left + right ──STFT──▶ │
       (2 s window, 8 kHz)         ▼
x_T ~ N(y, σ(T)²) ──▶ reverse OUVE SDE, 30 predictor-corrector steps,
                      score s_θ(x_t, y, t, e_ts) = NCSN++ U-Net ──▶ x̂_0 ──iSTFT──▶ target talker
```

* [METHOD.md](METHOD.md): the paper, equation by equation, and where each part lives in the code.
* [EVALUATION.md](EVALUATION.md): the windowed / alternating protocol, the metrics, and how to read every figure.

## Run it

```bash
cd src/diffusion                          # every script is run from here
PY=../../.venv/bin/python

$PY prepare_data.py                       # DONE once already: cache/diffusion (8 kHz sources + ECAPA embeddings)
$PY visualize_sde.py                      # forward-process figures (no training needed)

$PY train.py                              # G-DiffSpEx training; resumable (Ctrl-C, run again)
$PY plots.py --history                    # training curves

$PY evaluate.py                           # test set, 2 s windows, target L,R,L,R,...
$PY plots.py --eval test_alternate_2s_chunk
$PY visualize_sde.py --reverse            # reverse trajectories for both targets of one mixture
```

Window-length sweep (the model is fully convolutional, so it runs on any length):

```bash
for w in 0.5 1 2 4; do $PY evaluate.py --win_s $w --no_quality; done
$PY plots.py --compare test_alternate_0.5s_chunk test_alternate_1s_chunk test_alternate_2s_chunk test_alternate_4s_chunk
```

Other evaluations:

```bash
$PY evaluate.py --enroll mean                       # paper's "60s" embedding: all clean context outside the window
$PY evaluate.py --schedule left / right / random    # fixed or random target per window
$PY evaluate.py --first 1                           # alternate starting with RIGHT (swaps every window's target)
$PY evaluate.py --schedule eeg --subjects S1 S8     # target = ear the subject attended (179/184 markers)
$PY evaluate.py --n_steps 10                        # fewer reverse steps (faster, usually worse)
$PY evaluate.py --max_stimuli 2 --no_quality        # quick look
```

## Files

| File | Role |
|---|---|
| `config.py` | every setting: paths, paper hyperparameters, window length, splits |
| `data_io.py` | StimList, dichotic wav loading (channel 0 = left talker, 1 = right), EEG attention timeline |
| `prepare_data.py` | builds `cache/diffusion/`: 8 kHz sources + ECAPA-TDNN enrollment embeddings |
| `spec.py` | compressed complex STFT (paper Eq. 4) and its inverse |
| `sde.py` | OUVE SDE (Eqs. 5–9) and the predictor-corrector reverse sampler (Eq. 10) |
| `model.py` | NCSN++-style score U-Net with time and speaker embeddings added alternately (Fig. 2), loss (Eq. 11) |
| `dataset.py` | random training crops, scheduled evaluation windows, enrollment-embedding selection |
| `extract.py` | load a checkpoint and extract: mixture + embedding → waveform |
| `metrics.py` | SI-SDR, SI-SDRi, accuracy (correct talker), PESQ, STOI |
| `train.py` | training loop: Adam, warm-up, gradient accumulation, EMA, sampled validation, checkpoints |
| `evaluate.py` | windowed evaluation with a target schedule, stitched streams, CSV / JSON / wav |
| `plots.py` | training curves, per-evaluation figures, comparison across evaluations |
| `visualize_sde.py` | paper Fig. 1 on our data: forward and reverse processes |

## Data used

* `dataset/audio/mixed_XXX.wav`: dichotic stereo, 16 kHz, 60 s. **The two channels are the two
  talkers**, so clean references exist. The model sees the mono sum `y = left + right` at 8 kHz.
* `dataset/StimList.xlsx`: TrialID → file, ear/gender condition. All 62 files are used, including
  mix_100/mix_200, which were never presented to subjects but are valid audio.
* Splits by stimulus (same as `src/neurocodec`): val TrialIDs 3, 11, 19, 27, 35, 43, 51, 59; test
  TrialIDs 7, 15, 23, 31, 39, 47, 55, 61; train = the other 46 stimuli (46 min of audio).
* `dataset/eeg/`: only read by `--schedule eeg`, to choose each window's target from the subject's
  attention markers. The model itself never sees EEG.

## Outputs

| Where | What |
|---|---|
| `cache/diffusion/` | `sources_8k.npz`, `ecapa_embeddings.npz` |
| `checkpoints/diffusion/` | `last.pt` (resume), `best.pt` (best val SI-SDR, EMA weights), `epochNNN.pt`, `history.{json,csv}`, `ecapa/` |
| `results/diffusion/<tag>/` | `windows.csv` (one row per window), `summary.json`, `streams.npz`, `wav/`, `figs/` |
| `results/diffusion/figs/` | `training_curves.png`, `compare.png`, `sde_*.png` |

`<tag>` = `<split>_<schedule>_<win>s_<enroll>`, e.g. `test_alternate_2s_chunk`.

## Compute

* Score network: 38.7 M parameters (paper: 37.7 M).
* Training uses about 1.6 GB of GPU memory per sample. Defaults are batch 4 × 12 accumulation =
  48 (paper's effective batch), about 7 GB peak, so it fits next to other jobs on the 3090. On a
  free GPU, set `BATCH_SIZE = 12, GRAD_ACCUM = 4` in `config.py` for speed.
* Defaults: 150 epochs × 200 optimizer steps = 30 k steps. The paper trained 250 GPU-hours on 30 h of
  WSJ0-2mix; we have 46 min of training audio, so watch `val/si_sdr` in `history.csv` and stop or
  extend as needed. `train.py --epochs 300` continues from `last.pt`.
* Inference: 30 steps × (corrector + predictor) = 60 network evaluations per window.

## Extra dependencies

`speechbrain` (ECAPA-TDNN) must be installed **without dependencies**, or pip replaces the CUDA
torch build (already done in `.venv`):

```bash
pip install --no-deps speechbrain==1.1.1 HyperPyYAML==1.2.3 ruamel.yaml==0.18.17 ruamel.yaml.clib==0.2.15 sentencepiece==0.2.2
pip install pesq
```
