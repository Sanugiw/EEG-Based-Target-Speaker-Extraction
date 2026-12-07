# Encoder_NODE: conv front-end + two-speed neural CDE EEG encoder

A new EEG encoder for EEG-guided target speaker extraction with in-trial attention switching. It is
trained by **EEG-speech matching** (which talker does the EEG follow?), not left/right classification, and is
evaluated **without a TSE pipeline**: the two clean talker streams stand in for a perfect separator.

```
EEG 62 ch, 128 Hz  (train: hemisphere mirror, electrode dropout, noise)
 → per-subject Euclidean alignment (cache) → subject adapter 62×62
 → conv front-end: spatial filters 62→32, causal multi-resolution convs (k3/d1, k7/d2, k15/d4; SAASDNet GMR),
   128 → 64 Hz                                                     receptive field ≈ 0.45 s
 → initial state from the first 2 s (ODEBrain stage 1):
     z_g  band powers per electrode → GRU per electrode → graph layers (learnable mirror-symmetric
          adjacency) → mean over electrodes  (exactly invariant to a hemisphere swap)
     z_s  conv on front-end features + training noise (ODEBrain's controlled stochasticity)
 → two-speed neural CDE, RK4 on the 64 Hz grid, driven by the front-end path X(t):
     dz_f = [(g_f(z_f)+1)⊙h_f(z_f) − λ(z_s)·z_f] dt + F(z_f) dX      fast: speech tracking (memory ≲ 0.25 s)
     dz_a = ε·[(g_a(z)+1)⊙h_a(z) − λ_a·z_a] dt                       slow: attention context (ε = 0.05)
 → e(t) = head(z_f): 64-dim at 64 Hz, compared with each talker's speech embedding
 → tracker on the matching margin m = score(stream 0) − score(stream 1):
     du/dt = −κ(t)(u − α m),  κ from the slow state (fast at switches, slow when stable),
     g = σ(u/τ),  τ grows with p_switch (SAGE)
```

It is side-blind by construction, and `model.py` documents why:
- each talker is scored separately, by Pearson correlation over time;
- the tracker only sees the score difference, so swapping the streams flips u and turns g into 1 − g;
- the graph state is mirror-invariant.

All three properties were checked numerically (see "Checks" below).

## Commands (run from this folder)

```bash
cd src/Encoder_NODE; PY=../../.venv/bin/python
$PY data.py                         # cache/Encoder_NODE: EEG (~1 GB) + listens.json, ~1 min
$PY data.py --speech env            # optional: envelope features instead of the shared 28-band Mel

$PY train.py --stage 0              # self-supervised forecasting (ODEBrain-style), ~10 epochs
$PY train.py --stage 1              # EEG-speech matching, the main stage
$PY train.py --stage 2              # tracker + slow state, encoder frozen
$PY train.py --stage 3              # joint fine-tune, lr 1e-4
$PY evaluate.py                     # latest stage's best checkpoint, test split, with controls

$PY train.py --stage 1 --core gru   # ablation: GRU instead of the CDE (same front-end/init/losses)
$PY train.py --stage 1 --core none  # ablation: conv front-end only
$PY evaluate.py --core gru

$PY train.py --stage 1 --smoke --fresh   # 2 steps on a few listens: checks the loop (~20 s)
```

**Full queue (what was launched):** `run_all.sh` trains four runs one after another, each through stages 0–3,
then evaluates each on val and test:
- `cde_mel`: the proposal.
- `cde_env`: the same with envelope features.
- `gru_mel` and `none_mel`: the ablations.

`results.py` writes `results/Encoder_NODE/summary.md` and picks the best run on **validation** gate accuracy.
Logs go to `results/Encoder_NODE/logs/`.

```bash
tmux new -s encnode 'bash src/Encoder_NODE/run_all.sh'   # from the project root; rerun to resume
tmux attach -t encnode                                     # watch it (Ctrl-b d to detach)
$PY results.py                                             # table of finished runs
```

Checkpoints go to `checkpoints/Encoder_NODE/<run>/stage<k>_{last,best}.pt`; `--run` names the folder, and the
default is the core name.
- **Interrupting:** Ctrl-C and rerun to resume.
- **Finished stages** are marked in `last.pt` and skipped.
- **Starting point:** each stage starts from the previous stage's `best.pt`. `--init` overrides this; `--fresh` ignores `last.pt`.
- **Learning rate:** halves after 3 epochs without a better val metric (minimum 1e-5).
- **Early stopping:** after 10 epochs without a better val metric. The epoch counts in `config.py` are only upper bounds.
- **Smoke runs** write `smoke_*` files, which never mix with real runs.

**Speed (RTX 3090, cde core):** about 2.8 s per stage-1 step at batch 32, so roughly 10 min per epoch of
200 steps plus about 20 s of validation. The RK4 loop is launch-bound. To speed it up, set
`ODE_METHOD = "midpoint"` in `config.py` (2 evaluations per step instead of 4) or use smaller batches.

## Sweeps and analyses (stage 1, 2 seeds each; the seed range is the noise floor)

```bash
tmux new -s speech 'bash src/Encoder_NODE/run_speech_sweep.sh'   # speech input, GRU core -> $PY results.py --sweep sp_
tmux new -s arch   'bash src/Encoder_NODE/run_arch_sweep.sh'     # EEG core, env input    -> $PY results.py --sweep arch_
$PY speech_w2v.py                    # wav2vec 2.0 XLSR-53 layers 6/10/14/18, PCA 64 fit on train stimuli
$PY switch_timing.py                 # when does attention switch relative to the key press? (label-shift scan)
$PY hmm.py --runs gru_mel            # HMM filter / smoother on the 1 s matching margin
```

- **Speech input** (`sweep_sp.md`): envelopes (`env`) ≈ Mel > envelopes + wav2vec > wav2vec alone, on val and
  test. The default for later sweeps is `env`.
- **EEG core** (`sweep_arch.md`, `--core gru|dconv|ssm`, 0.23 M parameters each): `dconv` is a causal
  depthwise dilated conv stack (dilations 1–32, ~2 s receptive field); `ssm` is three S4D diagonal state-space
  layers (FFT convolution, timescales 31 ms–3 s). Mean val match 1 s: gru 55.2, ssm 55.0, dconv 55.0; test
  1 s 54.3 / 54.5 / 54.2; test 4 s 57.6 / 57.6 / 57.5. All within the seed range, so the core is not the limit.
- **Switch timing:** the attention change is at the key press (−0.19 s, 95% CI [−0.64, +0.36]). An apparent
  ~0.75 s delay comes from scoring causal 0.5 s windows at their end, plus the decoder's 0.25 s lag.
- **HMM:** no real-time gain over the windowed margin; the per-window evidence is too weak (d′ ≈ 0.2).

## Stages and losses

| Stage | Trains | Loss | Picks best by |
|---|---|---|---|
| 0 | encoder | MSE forecasting the next 0.125 s of 64 Hz EEG from z_f | val forecast MSE |
| 1 | front-end, init, fast CDE, speech tower, matcher | InfoNCE per 1/2/4 s window: attended talker vs unattended talker (same time) + both talkers from ≥ 4 s away in the same stimulus; + 0.1 × forecast | val balanced 1 s matching accuracy |
| 2 | slow CDE state, slow z0, tracker | gate BCE + 0.5 × switch BCE (triangular labels, R = 5 s, SGAD) + 0.05 × switch-aware smoothness (SAGE) | val balanced gate accuracy |
| 3 | everything | stage 1 + stage 2 losses + 0.1 × forecast | val balanced gate accuracy |

The fast state never reads the slow state, so stage 2 cannot change e(t).

## Data and split

- **EEG:** the released 128 Hz data, band-passed 0.5–32 Hz and z-scored per trial. Then Euclidean alignment per
  subject, with the reference covariance computed from **train** trials only.
- **Labels:** the 179/184 timeline. Samples before the first marker are unknown, and windows with label
  purity below 0.8 are ignored.
- **Speech:** the shared 28-band log-Mel per ear (`cache/audio_feats.npz`, from `src/saasdnet/prepare_data.py`),
  or `--speech env`. Stream order is randomised during training, and the model is never told which ear a
  stream came from.
- **Split:** by StimList TrialID, the same as the TSE folders. val 3, 11, …, 59; test 7, 15, …, 61; 44 train
  stimuli per subject.

## Evaluation (`results/Encoder_NODE/<tag>/summary.json`)

| Metric | Meaning |
|---|---|
| `match_{0.5,1,2,4}s` | attended talker's score > unattended talker's, per window. Reported as balanced / attend-left / attend-right, by attended gender, and by file set (mix 001–030 vs 031–060). **Attend-right is the honest number**, because the left talker is louder in most stimuli. |
| `mismatch_1s` | attended talker now vs the same talker 20 s away: does the EEG track speech at all? |
| `gate_window` / `gate_tracker` | decision every 0.25 s: sign of the 1 s margin / tracker gate. Each also reports Sw-F1 and latency (SGAD definitions, 5 s tolerance). |
| `oracle_tse` | g·left + (1−g)·right at 8 kHz, scored with SI-SDR(i) per attention segment against the attended talker. Each segment is clipped to ±30 dB, because a correct gate on clean streams is exact. Baseline: `always_left`. |
| controls | `mirror` (hemispheres swapped) should barely change matching accuracy. `shuffle` (EEG of another stimulus, same subject) should fall to ~50%. |

## Checks done when the folder was written

- **Graph state mirror test:** swapping the hemispheres changes z_g by at most 1.2e-7.
- **Stream swap:** margin → −margin and g → 1 − g exactly.
- **Causality:** zeroing future EEG leaves all earlier e(t) unchanged.
- **Smoke runs:** stages 0–3 and `evaluate.py` with controls run end to end; the `gru` and `none` cores
  run stage 1.
- **Size:** the cde core has 0.50 M parameters (gru 0.23 M, none 0.20 M). Most of the difference is the
  CDE's drive matrix F. For a size-matched ablation, raise `D_FAST` for the GRU run.

## Differences from the papers it borrows from

- **ODEBrain:** forecasts spectral graphs from a latent ODE. Here the ODE is a **controlled** ODE (the EEG
  keeps driving the state), forecasting targets raw 64 Hz EEG, and the graph only builds z0. The graph
  uses a learned, mirror-symmetric adjacency plus a GRU over node band powers; edge GRUs are left out.
- **SAASDNet:** the multi-resolution block is causal, and band splitting is learned by the convs instead of
  fixed sub-bands. There is no speaker head; in this dataset it would be a left/right classifier.
- **SGAD / SAGE:** the tracker is a continuous-time version of SGAD's adaptive smoothing, with SAGE's
  switch-dependent temperature and switch-aware smoothness. SAGE's latency alignment becomes the
  matcher's learned soft lag weights over 0–0.5 s.
