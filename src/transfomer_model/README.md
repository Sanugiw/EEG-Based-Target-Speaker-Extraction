# AASD Transformer Baseline

Reproduction of the Transformer classifier baseline from the AASD paper, as a
first step for an FYP eventually targeting EEG-based target-speaker
extraction. This is **not** the Xu et al. (2022) encoder–decoder model —
that's a separate, more complex architecture to attempt later.

## Project layout

```
AASD_Transformer/
├── data/
│   ├── raw/            # original .cnt files (not used by this pipeline)
│   ├── processed/       # <-- put the AASD processed .mat trial files here
│   └── stimuli/         # .wav stimulus audio (not needed for this baseline)
├── src/
│   ├── config.py         # all hyperparameters in one place
│   ├── utils.py          # seeding + trial-level train/val/test split
│   ├── dataset.py         # MAT loading, windowing, PyTorch Dataset, synthetic data
│   ├── stimlist.py         # parses StimList.xlsx (trial -> audio/ear-condition/trigger)
│   ├── inspect_mat.py      # run this on a real S{n}.mat file first (see Step 1)
│   ├── model.py           # the Transformer encoder classifier
│   ├── train.py           # training entry point (CLI)
│   └── evaluate.py        # metrics, confusion matrix, subject-wise accuracy
├── notebooks/
│   └── exploration.ipynb  # (create this) inspect one .mat file's structure
└── results/                # trained weights land here
```

## Step 0 — smoke-test the pipeline (no real data needed)

Before touching real EEG, confirm the whole pipeline (windowing → dataset →
model → training loop → evaluation) actually works:

```bash
cd src
python3 train.py --synthetic --epochs 15
```

This trains on synthetic EEG-shaped data with a deliberately easy,
class-dependent signal baked in. If accuracy doesn't land near 100% on this,
something in the pipeline is broken — debug that before moving to real data.

## Real dataset layout (yours)

```
dataset/
├── audio/
│   ├── mixed_001.wav
│   ├── mixed_002.wav
│   └── ...
├── eeg/
│   ├── S1/S1.mat      # ONE .mat file per SUBJECT (not per trial)
│   ├── S2/S2.mat
│   ├── ...
│   └── S18/S18.mat
└── StimList.xlsx
```

`StimList.xlsx` maps each `TrialID` to its stimulus files, a `Trigger` code
(11-72), and an `EarCondition` string like `"Left male, right female"`.
**It records the stimulus layout, not the attended side** — attention
(Left/Right) is a per-subject, per-trial behavioural label that must live
inside each `S{n}.mat`, most likely alongside the trial's event/trigger
marker. `src/stimlist.py` parses this file already (tested against your
upload — run `python3 stimlist.py ../StimList.xlsx` to see it work).

## Step 1 — inspect one real S{n}.mat file (do this before anything else)

I don't yet know how trials are packed inside `S1.mat` — continuous EEG cut
by trigger, a per-trial cell array, a 3D array, etc. — or which field holds
the attended-side label. Guessing here risks silently mislabeling every
training window, so run the inspector first:

```bash
cd src
python3 inspect_mat.py ../data/eeg/S1/S1.mat
```

It handles both legacy (`scipy.io.loadmat`) and MATLAB v7.3/HDF5 (`h5py`)
formats automatically, and recurses into nested structs. Paste the printed
field names/shapes back and `dataset.py::build_dataset_from_subjects()`
(currently a documented `NotImplementedError` scaffold) will get finished
against the real structure — specifically:

- which field is the continuous/epoched EEG,
- how trial boundaries and trigger codes are represented (should let us
  cross-reference against StimList's `Trigger` column, 11–72),
- which field carries the attended-side (Left/Right) label per trial.

## Step 2 — run on real data (once Step 1 is done)

```bash
cd src
python3 train.py --data_dir ../data/processed --window_sec 1.0
```

Repeat with `--window_sec 0.5` and `--window_sec 2.0` to reproduce all three
experiments. Expected ballpark results from the paper:

| Window | Reported accuracy |
|--------|-------------------|
| 0.5 s  | 69.54%            |
| 1 s    | 70.36%            |
| 2 s    | 71.23%            |

Don't be alarmed if your numbers land a few points off — the paper doesn't
fully specify the EEG→token embedding step (see `model.py` docstring), so
exact reproduction isn't guaranteed. The goal at this stage is "meaningfully
above chance (50%)", not an exact number match.

## Step 3 — subject-wise evaluation

`evaluate.py::subject_wise_accuracy` computes per-subject accuracy and the
mean ± SD across subjects. You'll need subject IDs for each window — the
simplest way is to derive them from the file naming convention in
`data/processed/` (e.g. `subjectXX_trialYY.mat`) when building `trial_ids`,
or track them alongside `trial_ids` in `build_windowed_dataset`.

## Design notes / things that are implementation choices, not paper facts

- **EEG → token embedding**: each time sample is projected from 64 channels
  to `d_model=256` via a linear layer, so every time point becomes one
  Transformer token. The paper describes the encoder architecture but not
  this embedding step.
- **Positional encoding**: off by default (`use_positional_encoding=False`
  in `AASDTransformer`), since the paper doesn't mention it. Try turning it
  on as an ablation.
- **Trial-level splitting is mandatory**: `utils.trial_level_split` ensures
  every window from one trial stays in the same split, avoiding the
  leakage the paper is careful to avoid with its 8:1:1 trial-level split.

## Known caveat to document in your FYP report

Attention labels are derived from behavioural switch/button-press markers,
so EEG near a label may contain motor-related activity alongside genuine
attention-related activity. Don't try to solve this in the baseline —
just note it, and revisit with the passive-listening control condition
later.
