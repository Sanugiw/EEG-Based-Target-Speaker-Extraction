# LateralGAT on the AASD dataset

A small graph attention network (about 104k parameters) for Left/Right auditory attention decoding from 2 s EEG
windows. It is built around the idea that attending left versus right shows up as a difference between the two
hemispheres. The design draws on the graph-based EEG models in `Docs/ODEBrain.pdf` and `Docs/GRFBrain.pdf`
(spectral node features, sparse graphs, attention biased by edge features), adapted to short windows and to
generalising across subjects. Run every command from the project root.

Evaluation is leave-one-subject-out on all 18 subjects, using the REVE and CBraMod scripts' validation split,
band-power baseline and bootstrap code with the same seed. Their runs used 1 s and 4 s windows, so compare
against them with that in mind.

## Model

```
2 s EEG (62 ch, 128 Hz) -> band-pass 1-45 Hz -> per-subject alignment (Euclidean alignment, no labels)
  -> node encoder, the same weights for every channel:
       log band power (delta..gamma) over 0.5 s sub-windows + 16 learned temporal filters -> log power
  -> + embedding of the channel's mirror pair (P7 and P8 share one)
  -> 3 x [GATv2 over the montage graph + feed-forward], pre-norm residual
       graph: 6 nearest electrodes (made symmetric) + the 27 left/right mirror pairs + self-loops
       edge features: distance, is-mirror-pair, is-self-loop
  -> antisymmetric readout: z = sum over the 27 pairs of w_p . (h_left - h_right);  Right if z > 0
```

Everything before the readout treats mirror partners identically, and the graph is mirror-symmetric, so
swapping the hemispheres of the input flips the prediction exactly (`check_lateral_gat.py` verifies this).
Training additionally mirrors a random half of each batch (P7 <-> P8, ..., label flipped).

## Files

| File | What it does |
|---|---|
| `montage.py` | Mirror pairs, electrode positions (REVE's position bank, made mirror-symmetric, cached in `cache/lateral_gat/positions.npy`), graph and edge features |
| `data.py` | Band-pass, per-subject alignment (`ea` or `zscore`) and 2 s windows (same windows as the REVE/CBraMod scripts) |
| `model.py` | `LateralGAT`: node encoder, dense GATv2 with edge features, antisymmetric or flatten readout |
| `check_lateral_gat.py` | Sanity checks: graph symmetry, mirror antisymmetry, aligned data, forward pass |
| `train_loso.py` | LOSO training with mirror augmentation, Mixup, early stopping and a band-power baseline |
| `run_ablations.sh` | Full model plus four one-change ablations, then `summarize.py` |
| `summarize.py` | Table of all runs -> `results/lateral_gat/summary.md` |

## Run

```bash
# 1. Sanity checks (~30 s)
PYTHONPATH=src .venv/bin/python src/lateral_gat/check_lateral_gat.py --subject S1

# 2. Full model, 18 folds (~1-1.5 h)
PYTHONPATH=src nohup .venv/bin/python src/lateral_gat/train_loso.py --output-dir results/lateral_gat/full_2s \
    > results/lateral_gat/full_2s.log 2>&1 &

# 3. Full model + ablations, one after another (~5-8 h), then the summary table
nohup bash src/lateral_gat/run_ablations.sh > results/lateral_gat/ablations.log 2>&1 &
```

| Run (`run_ablations.sh`) | Change | Question it answers |
|---|---|---|
| `full_2s` | none | reference |
| `no_graph_2s` | `--graph none` (self-loops only) | Does message passing between channels help? |
| `flatten_2s` | `--readout flatten` | Does the left-minus-right constraint help? |
| `no_mirror_aug_2s` | `--mirror-prob 0` | Does the hemisphere-swap augmentation help? |
| `zscore_2s` | `--alignment zscore` | Does Euclidean alignment beat a per-channel z-score? |

Each output directory holds `config.json`, `results.json` (per fold: scores, CIs, training history, band power),
`summary.json` and `fold_<subject>_state.pt` (best model, ~0.5 MB). A rerun with the same `--output-dir`
skips finished folds.

Each fold reports two test scores:

* `test_bal_acc`: predictions as they are.
* `centered_test_bal_acc`: after subtracting the median score over the test subject's windows, so half are
  predicted Right. This uses only the subject's unlabelled outputs, the same as a calibration recording would.

Euclidean alignment likewise uses the held-out subject's unlabelled EEG.

## Resources

Measured on the shared RTX 3090: loading and aligning 27,664 windows takes about 45 s, and an epoch takes about
9 s including validation. About 4 GB of GPU memory are used. Expect 3-6 min per fold (at most 40 epochs, early
stopping with patience 8), so 1-1.5 h per 18-fold run. Disk use is under 10 MB per run.

## Design notes

* **Euclidean alignment** whitens each subject with the inverse square root of its mean trial covariance. The raw
  covariance has a condition number of about 4e5, so it is shrunk 10% towards a scaled identity
  (`--ea-shrinkage`). The aligned channels are nearly uncorrelated (mean |off-diagonal| 0.02 on S1). Channel
  variances end up below 1, which the BatchNorm in the node encoder absorbs.
* The node encoder normalises with **BatchNorm rather than LayerNorm**, so each channel's absolute power, and with
  it the left/right difference, is kept.
* **The graph is fixed**: electrode positions, not correlations. A correlation graph estimated from a single 2 s
  window of 62 channels is noisy and differs between subjects, which ODEBrain's own ablations also flag.
* The data stay at 128 Hz. They are already low-passed at about 45 Hz, and resampling only matters for the
  foundation models.
