# sage_trust — the TRUST-TSE two-stage recipe applied to SAGE

Question: does *breaking shortcut learning* (Shin et al., "Breaking Shortcut Learning for Cross-Trial EEG-Guided Target
Speech Extraction via Two-Stage Training", arXiv 2606.24164; `Docs/` / `2606.24164v1.pdf`) change the performance of the
SAGE switch-aware gate (Wang et al., arXiv 2608.01623; implementation in `src/sage/`, **left untouched**) on AASD?

Run from this folder: `cd src/sage_trust ; PY=../../.venv/bin/python`.

| file | role |
|---|---|
| `config.py` | paths, all hyper-parameters (`Cfg`); SAGE values copied from `src/sage/sage.ipynb`, TRUST values from the paper; deviations marked `DEVIATION` |
| `data.py` | `python data.py` builds `cache/sage_trust` (EEG npy, log-mel of both ears, listens); labels, splits, `Windows` dataset (EEG, gate target, attended / ignored / negative mel) |
| `model.py` | SAGE blocks (copied), TRUST audio encoder, InfoNCE, confidence weighting, SAGE loss |
| `train.py` | `--arm baseline` (SAGE end-to-end) / `--arm trust` (stage 1 + stage 2) |
| `evaluate.py` | metrics, stress tests, trial-identity probe, `--summarize` table over arms and seeds |
| `run_all.sh` | the whole comparison (3 seeds) |

## What the two arms are

**baseline** = `EEGOnlySAGE` of the notebook, trained end-to-end: feature extractor (2 conv) → soft latency alignment →
switch-aware gate (soft gate, switch head, local diffusion); loss = BCE(gate, left/right target) + switch-aware TV +
MC-dropout-uncertainty-weighted smoothness. 4 s windows / 2 s stride, 62 ch @ 128 Hz, raw EEG, 38 916 parameters.

**trust** = the same architecture trained in the paper's two stages:
1. *Stage 1, shortcut-resistant contrastive pre-training.* EEG encoder F_θ = SAGE feature extractor + latency alignment +
   1×1 projection → z (48 × T). Audio encoder H_ψ (Table S2 of the paper, 0.30 M parameters) turns the log-mel (8 kHz, 80 bins,
   10 ms hop) of the **attended stream** into a (48 × T_a) sequence, resampled to T. Score `s(z,a)` = time-averaged cosine
   similarity; loss = InfoNCE (τ = 0.07) with the positive = attended speech aligned with the EEG and 7 **attended-stream
   negatives**: other non-overlapping windows of the *same listen's* attended stream, restricted to windows whose dominant
   attended ear equals the positive's, so neither trial identity nor left/right can separate negatives from the positive.
   Early stopping on the validation "attended-vs-ignored" accuracy `s(z,a_att) > s(z,a_ign)`.
2. *Stage 2, EEG-guided gate with confidence weighting.* F_θ and H_ψ are frozen (BatchNorm in eval); only SAGE's gate
   (6 275 parameters, same architecture and loss as the baseline) is trained on the frozen aligned features. Per window,
   Δ = s(z,a_att) − s(z,a_ign), w = tanh(κΔ), κ = 5. `posneg` (TRUST-TSE): gate-BCE weight |w|, and where w < 0 the target is
   the **ignored** ear (paper Eq. 5–6, the SI-SDR target s* ↔ gate target). Ablations (as the paper's Table 6): `none`
   (two-stage, true label, weight 1) and `pos` (weight max(w,0), true label).

Mapping of the paper's TSE objects to SAGE: extractor G_φ → SAGE gate; attended / ignored speech s_att / s_ign → the ear
stream the subject attended / did not attend at each moment (from the 179/184 markers, spliced per mel frame; ear
channels RMS-normalised first to remove the released files' level imbalance); trial identity shortcut → see *Caveats*.

## Protocol
* **Splits** (`--split`): `trial` (default) = the notebook's per-subject random 80/10/10 trial split, `default_rng(seed)`;
  `stimulus` = the TSE protocol split by StimList TrialID (val 3,11,…; test 7,15,…): no test stimulus is heard in training
  by any subject. Seeds 42/43/44 change split *and* initialisation; every arm of a seed uses the same split.
* Model selection for every arm: lowest validation loss on the **true** labels (unweighted), patience 20, ≤ 100 epochs.
* Metrics (`evaluate.py` docstring): sample accuracy, balanced accuracy, left-F1, switch P/R/F1/latency (notebook
  definitions), majority-class accuracy, and three diagnostics of shortcut use: 30 s EEG roll, trial-label mismatch, and a
  linear trial-identity probe (vs. an untrained-encoder floor `random_init`).

## Caveats (read before interpreting the numbers)
* **S4 is skipped**: `dataset/eeg/S4/S4.mat` is corrupt in this checkout (zlib checksum error); 17 subjects are used.
* AASD is not KUL: attention switches ~6 times per trial and ~50 % of every trial is each ear, so "trial → target" is
  *not* a label shortcut here the way it is in KUL (one fixed target per trial). Other trial-linked cues (slow drift,
  subject/electrode signatures, stimulus-evoked content) can still exist; the probe and the roll test measure them.
* Stage-1 negatives share the positive's ear on purpose (paper); this removes lateralisation from the contrastive
  objective, which may be the cue SAGE relies on. `--neg any_ear` is the ablation (arms `trustany_*`).
* The trial split lets a stimulus heard in training by other subjects (and, for S8–S11, by the same subject) appear in the test
  set; use `--split stimulus` for the strict version.
* Not reproduced: the paper's *training-time* trial-permutation test (needs retraining), 4-fold structure, speech extractor.
* Shortened vs the notebook: 100 epochs / patience 20 (notebook 200 / 100); stage-1 batch 32 (paper 64).
