# CBraMod on the AASD dataset

Fine-tuning of CBraMod (Wang et al., ICLR 2025; `Docs/CBraMod.pdf`) for Left/Right auditory attention decoding,
as a second EEG foundation model next to REVE (`src/Encoder/`). Run every command from the project root.

The fine-tuning script uses the REVE scripts' subject draw, windows, validation trials, probe and bootstrap
code with the same seed, so its numbers compare directly with `results/Encoder/reve_finetune_loso*`.

## Files

| File | What it does |
|---|---|
| `cbramod_model.py` | CBraMod backbone vendored from the official repo (MIT), and `load_cbramod()`, which downloads the pretrained weights from Hugging Face (`weighting666/CBraMod`, pinned revision, ~20 MB) |
| `cbramod_data.py` | Preprocessing and window loading: 128 -> 200 Hz, band-pass 0.3-75 Hz, units of 100 uV, windows reshaped to `(62, seconds, 200)` 1 s patches |
| `check_cbramod.py` | Sanity check: loads the weights and measures masked-patch reconstruction on one subject for each input scaling |
| `cbramod_finetune_loso.py` | LOSO fine-tuning with frozen-probe and band-power baselines on the same folds |

## Run

```bash
# 1. Sanity check (~30 s)
PYTHONPATH=src .venv/bin/python src/cbramod/check_cbramod.py --subject S1

# 2. Same 5 test subjects as results/Encoder/reve_finetune_loso (S2 S8 S11 S12 S18), 4 s windows
PYTHONPATH=src .venv/bin/python src/cbramod/cbramod_finetune_loso.py --n-test-subjects 5

# 3. All 18 subjects held out in turn, 1 s windows (compare with reve_finetune_loso_1s_all)
PYTHONPATH=src .venv/bin/python src/cbramod/cbramod_finetune_loso.py --window-seconds 1 \
    --test-subjects S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 S13 S14 S15 S16 S17 S18 \
    --output-dir results/cbramod/finetune_loso_1s_all
```

Results go to `--output-dir` (default `results/cbramod/finetune_loso`): `config.json`, `results.json` (per fold:
metrics, per-epoch history, baselines), `summary.json` (means), and `fold_<subject>_state.pt` (best fine-tuned
model, ~20 MB). Finished folds are skipped when a run is restarted with the same output directory.

Ablations:

* `--scaling subject`: REVE-style per-subject z-score instead of 100 uV units;
* `--head avgpool` / `--head all_patch_reps`: the CBraMod repo's heads (the default `channels` head is the
  REVE scripts' one; `all_patch_reps` adds ~40M head parameters for 4 s windows);
* `--window-seconds 1|2|4|8`.

## Training recipe

1. Head only, backbone frozen: 3 epochs, lr 1e-3.
2. Full fine-tuning: backbone lr 1e-4, head lr 5e-4, AdamW (weight decay 0.05), one warmup epoch then per-step
   cosine decay over 30 epochs, label smoothing 0.1 (as in the CBraMod repo). Mixup (alpha 0.2), gradient
   clipping 1.0 and early stopping on validation trials (patience 6) are the same as in the REVE pipeline.

The whole backbone is fine-tuned rather than using LoRA because it has only 4.9M parameters.

## Resources

Measured on the RTX 3090 with 4 s windows:

* Loading and preprocessing all 18 subjects: about 1-2 min. All 12,182 windows are kept on the GPU in float16
  (1.2 GB).
* GPU memory: about 2 GB in total at batch size 64.
* Speed: about 16 s per full fine-tuning epoch (including validation and test evaluation), so at most about
  8 min per fold over 30 epochs. Baselines take about 1.5 min per fold.
* Totals: about 45 min for 5 folds and about 2.5-3 h for all 18 folds. REVE LoRA took 20-30 min per fold.
* Disk: about 20 MB of weights in the Hugging Face cache, plus about 20 MB per fold checkpoint.
* Packages: nothing new; `huggingface_hub` comes with `transformers`.

## Preprocessing notes

* CBraMod was pretrained on data in units of 100 uV, while REVE uses z-scores. On S1, the frozen model's
  normalized MSE on masked patches is 0.45 with 100 uV units and 0.83 with z-scores (1.0 = predicting zeros),
  so `uv100` is the default.
* The AASD recordings are already low-passed at about 45 Hz with no line noise, so the paper's 60 Hz notch is
  not applied and its 75 Hz cut-off has no effect.
* Pretraining dropped every sample above 100 uV. AASD has 0.01-1.7% such samples per subject; they are kept
  and clipped at +-500 uV.
* The band-power baseline is computed on the scaled input. With `uv100` it therefore sees absolute power
  rather than per-subject z-scored power, so its numbers can differ slightly from the REVE runs' band-power
  baseline.
