# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Research code for the **AASD dataset** (auditory attention switch decoding): 18 subjects (S1–S18) listen to
60 s dichotic two-talker mixtures and switch their attention between the left and right ear several times per
trial while 62-channel EEG is recorded. Each `src/<name>/` folder reimplements **one paper** on this dataset
and is a self-contained pipeline. There is no package, build, linter or test suite; scripts are run directly.
The papers are in `Docs/` (and `src/sage/*.pdf`).

Two task families:

| Task | Folders | Input → output |
|---|---|---|
| Attention decoding (left/right, switch detection) | `transfomer_model`, `Encoder` (REVE), `cbramod`, `lateral_gat`, `saasdnet`, `sgad`, `sage` | EEG (+ speech features) → attended ear |
| Target speaker extraction (TSE) | `diffusion` (DiffSpEx), `flowtse` (FlowTSE) | mixture + clean enrollment → target talker; `flowtse` targets the truly attended talker (179/184 markers), `diffusion` an artificial L/R schedule |
| EEG-guided extraction | `neurocodec` | mixture + EEG → attended talker (DAC codec latents) |
| EEG-guided TSE with switching inside the TSE block | `switch_tse` | mixture + EEG → attended talker: stay/switch filter (hazard + matching evidence from its own adapted copy of NODE_V2, `eeg.py`; `src/NODE_V2` untouched) → talker memory → flow matching on DAC latents with confidence-gated guidance |

`transfomer_model` is the real (misspelled) package name; other folders import it, so do not rename it.

## Environment

- Use the project venv: `.venv/bin/python` (Python 3.10, torch 2.5.1+cu121). One shared RTX 3090.
- Install with `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121`.
- `speechbrain` (+ its pinned deps) and `vocos`/`encodec` must be installed with **`--no-deps`** (exact commands in
  `requirements.txt`); a normal install replaces the CUDA torch build.
- Pretrained weights are downloaded on first use (REVE `brain-bzh/reve-base` via `trust_remote_code`, CBraMod,
  ECAPA-TDNN, Vocos, DAC, wav2vec 2.0, DNSMOS onnx).
- The disk is nearly full (~8 GB free). Check `df -h /` before long runs or cache builds, keep optimizer state
  only in `last.pt`, and ask before deleting anything under `checkpoints/`, `results/` or `cache/`.
- Run one training job at a time; two concurrent jobs can exhaust GPU or host memory. Long runs go in tmux.

## Dataset facts (shared by every pipeline)

- `dataset/eeg/S<n>/S<n>.mat` → `EEG_new.data` is **(62 channels, 7680 samples, 60 trials)** at 128 Hz.
  The channel and trial axes are easy to swap (StimList has 62 rows); a swapped array still looks like EEG but
  is unrelated to the audio. `src/neurocodec/dataset_io.py` asserts the layout and
  `src/neurocodec/check_dataset.py S1` is the alignment gate.
- `EEG_new.event` rows are `[type, latency, urevent, duration, trial]`. Types 11–70 are the stimulus trigger
  (= StimList `Trigger`, whose `MixFile` `mix_NNN` is `dataset/audio/mixed_NNN.wav`); 71/72 (`mix_100`,
  `mix_200`) were never presented. S8–S11 heard 30 stimuli twice instead of 60 once.
- `179` = attention switches to **left**, `184` = to **right**; each holds until the next marker. Pipelines
  differ on the lead-in before the first marker (dropped vs. held from t = 0).
- Audio is dichotic 16 kHz stereo: **channel 0 = left ear, channel 1 = right ear**, so clean references
  exist and "left/right" labels map directly to audio channels (the two channels are uncorrelated: coherence
  ~0.001, so there is no HRTF crosstalk in the released files, although the dataset paper describes HRTF
  spatialization at ±90°). The talkers swap sides: `mix_001`–`mix_030` are "Left male, right female",
  `mix_031`–`mix_060` "Left female, right male" (540 presentations each).
- Levels in the released files do **not** match the paper's RMS normalization: the female talkers of
  `mix_001`–`mix_030` (always on the right) are ~7 dB quieter in active speech than every other group
  (−34.1 ± 4.8 dB vs. −27.3 ± 0.7 for the `mix_031`–`mix_060` females; males −29.3 / −28.3 dB on left / right).
  This is a file-set effect, not a right-ear gain (the males are not quieter on the right). Net left-minus-right
  file RMS: +4.7 dB in `mix_001`–`030`, +1.2 dB in `031`–`060`; the left channel is louder in 49 of 60 stimuli.
  Whether listeners heard this imbalance (the paper reports 65 dB SPL presentation) cannot be checked here.

## How scripts are run (two conventions)

**Flat folders** — modules import each other by bare name (`import config as C`, `import saasd_config as cfg`).
Paths in each config are absolute from the project root.
- `diffusion`, `flowtse`, `neurocodec`, `switch_tse`: `cd src/<name>` first, `PY=../../.venv/bin/python`.
- `saasdnet`, `sgad`: run from the project root via the script path (`.venv/bin/python src/sgad/train_sgad.py`).

**Package style** — run from the project root with `PYTHONPATH=src`; imports are `Encoder.x`, `cbramod.x`,
`transfomer_model.x`. Cross-folder dependencies:
- `Encoder` and `cbramod` load EEG through `transfomer_model.data_utils` (`load_subject_mat`, `subject_windows`).
- `cbramod` reuses `Encoder.reve_finetune_loso` (subject draw, validation split, probe baseline),
  `Encoder.reve_cross_subject.bootstrap_ci` and `Encoder.band_power`, with the same seed, so CBraMod and REVE
  numbers compare fold-for-fold. Changing those REVE helpers changes CBraMod results too.
- `lateral_gat` (custom graph attention encoder, 2 s windows) reuses the same REVE helpers and
  `Encoder.analyze_reve_embeddings.CHANNELS`; electrode positions come from REVE's position bank once and are
  cached in `cache/lateral_gat/positions.npy`.

`sage` is standalone scripts with constants at the top (`SUBJECT`, `TEST_TRIAL`) plus exploratory notebooks.

Outputs always go to `<root>/{cache,checkpoints,results}/<folder>/`. Exception: `saasdnet/prepare_data.py`
writes the shared `cache/meta.pkl`, `cache/S*_bands.npy` and `cache/audio_feats.npz`, which **both SAASDNet and
SGAD read**; if `S*_bands.npy` is missing, regenerate it before training either.

## Commands

Folders with a README (`diffusion`, `flowtse`, `neurocodec`, `switch_tse`, `cbramod`, `lateral_gat`, `sgad`) document their full command
set there; `diffusion` and `flowtse` also have `METHOD.md` (paper → code) and `EVALUATION.md` (protocol,
metrics, figures). Key entry points:

```bash
# TSE (cd into the folder; PY=../../.venv/bin/python)
$PY data.py / prepare_data.py               # build cache/<folder> (flowtse / diffusion)
$PY train.py                                # resumable from checkpoints/<folder>/last.pt (Ctrl-C, rerun)
$PY evaluate.py                             # test split, 2 s windows (flowtse: attended talker, every 1 s + overlap-add; diffusion: L,R,L,R,...)
$PY evaluate.py --max_stimuli 2 --no_quality   # quick smoke test (flowtse: --max_listens 2)
$PY plots.py --eval <tag> / --compare <tag> ... # tags of the folder's own results/<folder>/ runs
$PY results.py                              # flowtse: final_results.csv from results/flowtse/test_attended_*/summary.json

# NeuroCodec (cd src/neurocodec)
$PY check_dataset.py S1 && $PY prepare_data.py && $PY pretrain_eeg.py && $PY train.py && $PY evaluate.py --split test

# SAASDNet (from the root; config defaults ./eeg and <eeg_root>/StimList.xlsx do not match this layout)
.venv/bin/python src/saasdnet/prepare_data.py --eeg_root dataset/eeg --audio_root dataset/audio --stim_list dataset/StimList.xlsx
.venv/bin/python src/saasdnet/train_saasdnet_3stage.py [--stages 3] [--window_sec 0.5] [--subjects S1 S2 S3]
.venv/bin/python src/saasdnet/summarize_table1.py

# SGAD (from the root)
.venv/bin/python src/sgad/evaluate_sgad.py             # decision layers (HSMM default, SGAD, baselines) from saved checkpoints, ~3 min
.venv/bin/python src/sgad/export_decisions.py          # per-window P(right) + decision for every trial (LOAO) -> cache/sgad/
.venv/bin/python src/sgad/train_sgad.py --protocol loto|loao [--folds 0] [--eeg_on_cpu]

# REVE / CBraMod / baseline Transformer (from the root)
PYTHONPATH=src .venv/bin/python src/Encoder/reve_finetune_loso.py --n-test-subjects 5
PYTHONPATH=src .venv/bin/python src/cbramod/check_cbramod.py --subject S1      # ~30 s sanity check
PYTHONPATH=src .venv/bin/python src/cbramod/cbramod_finetune_loso.py --n-test-subjects 5
PYTHONPATH=src .venv/bin/python src/lateral_gat/check_lateral_gat.py --subject S1   # ~30 s sanity check
PYTHONPATH=src .venv/bin/python src/lateral_gat/train_loso.py                       # 18 LOSO folds, 2 s windows
bash src/lateral_gat/run_ablations.sh                                               # full model + 4 ablations
PYTHONPATH=src .venv/bin/python src/transfomer_model/train.py --data_root dataset/eeg   # default ./eeg is wrong
```

The REVE/CBraMod LOSO and probe scripts append to `results.json` in their output directory and skip finished
folds/stages, so rerunning with the same `--output-dir` resumes. There are no unit tests: verify a change with
the quick modes above (`--max_stimuli 2` / `--max_listens 2` with `--no_quality`, `--subjects S1 S2 S3`, `--folds 0`,
the check scripts).

## TSE protocol

Shared by `diffusion` and `flowtse` (copy, do not import, for a new TSE method):
- Splits by StimList **TrialID**: val 3, 11, 19, 27, 35, 43, 51, 59; test 7, 15, 23, 31, 39, 47, 55, 61;
  train = the other 46 stimuli (`mix_100`/`mix_200` included; they were never presented, so no attention labels).
- Model input is the mono sum `left + right`. Enrollment is clean audio of the target talker from the same
  stimulus, never overlapping the window; in evaluation a 4 s chunk on a 2 s grid.
- Metrics (SI-SDR, SI-SDRi, accuracy = extracted the correct talker, PESQ, STOI) are computed at 8 kHz by
  default.

The target differs, so their numbers are **not directly comparable**:
- `diffusion` (DiffSpEx): 2 s windows tiled from t = 0 with an artificial target schedule (alternating L, R, L, R;
  `--schedule left|right|random|eeg`, `--first 1`). Its bar on 2 s test windows: 100 % accuracy, 14.3 dB SI-SDR.
  Result folders `results/diffusion/<split>_<schedule>_<win>s_<variant>/`.
- `flowtse`: the target is the talker the subject **actually attended**. Per listen (subject × EEG trial) the
  179/184 markers become segments exactly as `saasdnet` `trial_info` does (lead-in before the first marker
  dropped; `cache/flowtse/listens.json` matches `cache/meta.pkl`). 2 s windows from the first marker, label =
  majority, purity recorded; training every 1 s with purity >= 0.8; 144 test listens.
  `evaluate.py`: windows every `--hop_s` (default 1 s), label-aware overlap-add (each sample from windows of the
  talker attended at that sample), scored per true attention segment (`segments.csv`) and per listen against the
  exactly attended talker. Result folders `results/flowtse/<split>_attended_<win>s_hop<h>s_<vocoder>/` with
  `segments.csv`, `summary.json`, `streams.npz`, `wav/`, `figs/`.

`flowtse` is the reference layout for a new method: `config.py`, `data.py` (`python data.py` builds the cache),
`model.py`, `metrics.py`, `train.py`, `evaluate.py`, `results.py`, `plots.py`, plus `README.md`, `METHOD.md`
and `EVALUATION.md`. Prefer few modules, one per pipeline stage, over many small files.

## Attention-decoding splits differ per folder

Numbers are only comparable within the same split scheme: `transfomer_model` splits trials 80/10/10 per subject;
`saasdnet` splits by stimulus 8:1:1 (identical for every subject); `sgad` uses `loto` (a third of each
subject's trials), `loao` (20 of 60 stimuli) or `si`; `Encoder`/`cbramod`/`lateral_gat` use leave-one-subject-out
with validation trials from the training subjects only; `neurocodec` and `switch_tse` split by StimList TrialID (8 val / 8 test).
