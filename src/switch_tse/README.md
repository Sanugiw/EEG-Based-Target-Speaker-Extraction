# switch_tse: EEG-guided generative TSE with the switching module inside the TSE block

Implementation of `Docs/TSE_switching_module.pdf`. The generator outputs only the attended talker, and a
switching module decides at every step whether the listener still attends the talker in memory.
**One EEG encoder:** NODE_V2 gives both the switch hazard h(t) and the matching margin m(t). The pipeline uses its
own adapted copy (`eeg.py`) with NODE_V2's trained weights; Stage 1 fine-tunes only that copy.

```
EEG ──► NODE_V2 encoder (frozen) ── hazard h(t) ─────────────────────────────┐
                                └─ e(t) ─► NODE_V2 matcher: m(t) = r(e, ŝ) − r(e, x − ŝ)
                                                                             ▼
                          stay/switch semi-Markov filter ─► P(other) ─► talker memory c(t) (ECAPA)
                                                │ w(t) = (1 − 2 P(other))₊^γ        │
mixture x ─► DAC enc ─► flow-matching generator ◄────────────────────────────────────┘
                                └─► DAC dec ─► s_c ─► output (1 − w) x + w s_c;  s_c and x − s_c fed back
```

| File | Stage |
|---|---|
| `config.py` | all settings (paths, split, filter, generator, training, evaluation) |
| `eeg.py` | this folder's adapted copy of the NODE_V2 parts it uses (encoder of the `conv`/`fs` run, speech tower, matcher) + EEG store and decision grid; loads NODE_V2's trained weights (reproduces its margins within 1e-4). `src/NODE_V2` is neither imported nor changed |
| `evidence.py` | evidence of the copy before Stage 1 (comparison) and SGAD's (outside reference only) |
| `diagnose.py` | why the closed loop stays at chance: evidence AUC per split, longer averaging, per subject, hazard, switch-aligned accumulation, closed-loop segment costs -> `diagnosis.md/.json` (CPU, ~1 min) |
| `switch.py` | the switching module: filter, talker memory, guidance weight; fitted on val, tested with a perfect extractor |
| `data.py` | stimuli, ECAPA memory embeddings, DAC latent statistics, training crops |
| `model.py` | frozen DAC, the flow-matching generator, guided sampling |
| `switching.py` | Stage 1: trains NODE_V2's speech tower / matcher / heads + the filter with the switching loss; exports evidence |
| `train.py` | two stages: switching (until the val switching loss reaches its target), then the generator; resumable |
| `report/` | `make_report.py` builds `Docs/TSE_switching_module.pdf` (design + results, filled from `results/switch_tse/v2/*.json`; run with `~/.venvs/docs/bin/python`), `diagram.py` the block diagram, `watch_report.sh` rebuilds the PDF when results change |
| `run_v2.sh` | the v2 run end to end, queued until other GPU pipelines leave room |
| `evaluate.py` | `--mode clean`: generator with a correct memory; `--mode loop`: closed loop on whole test listens |

## Second run (v2): what changed

All v2 outputs go to `cache|checkpoints|results/switch_tse/v2/`; the first run's (v1) stay in the parent folders.

| Change | Why (v1 analysis) |
|---|---|
| Loudness normalisation: both talkers to −28 dB active level, mixture re-made (`data.py`) | the left talker is louder in 49/60 files; it steered the memory and the evidence |
| Neutral start: probe extraction of [0, 4) s, the memory starts as one of the two talkers at random | v1 started from the mixture's embedding and locked onto the louder left talker (73 % of segments) |
| Two-stage training (`train.py`): Stage 1 trains NODE_V2's speech tower, matcher, e(t) / hazard heads + the filter with the switching loss until the val NLL reaches 0.60 (or plateaus); filter refitted on val; Stage 2 trains the generator | NODE_V2's evidence was the main limit (d′ = 0.18 per 2 s window) |
| Generator 92.5 M parameters (12 × 640, v1: 41 M), 16 Euler steps (v1: 8), steps grid 8 / 16 / 32 in the clean test | +1.6 dB on the easiest targets vs a +6.8 dB DAC codec ceiling |
| STOI and narrow-band PESQ next to SI-SDR | SI-SDR undervalues codec-based generation |

```bash
tmux new -d -s switchtse_v2 'bash run_v2.sh <pid> <pid> 2>&1 | tee -a ../../results/switch_tse/v2/run_v2.log'
```

### Refine step (after v2, `run_v3.sh`)

The v2 analysis showed the output keeps the other talker 18 dB down (SIR) but has artifacts (SAR +1.2 dB): the
generator re-synthesises the waveform, so its phase does not match the reference. Three fixes, run after v2:
1. `train.py --stage refine`: fine-tune `best.pt` with the flow loss + a waveform loss (multi-resolution Mel L1 +
   0.05 × −SI-SDR) on the one-step estimate x̂₁ = x_t + (1 − t) v, decoded by the frozen DAC decoder over a random 1 s
   chunk (items with t ≥ 0.5) -> `refine_best.pt` (starts as a copy of `best.pt`).
2. Euler steps chosen on the validation stimuli (8 / 16 / 32).
3. Mask post-filter (`model.postfilter`): a mask from |output| and |mixture − output| applied to the mixture's STFT,
   so the output keeps the mixture's own phase (power 1 or 2, chosen on validation). It refines the single output;
   no second talker is extracted or gated. Every test reports outputs with and without it.

```bash
tmux new -d -s switchtse_v3 'bash run_v3.sh 2>&1 | tee -a ../../results/switch_tse/v2/run_v3.log'   # waits for v2
```

## Commands (run from this folder)

```bash
cd src/switch_tse; PY=../../.venv/bin/python
$PY evidence.py                    # NODE_V2 margin + hazard for all 1080 listens (~1 min)
$PY switch.py                      # fit the switching module on val, test with a perfect extractor (~5 min)
$PY data.py                        # ECAPA embeddings + DAC latent stats (~3 min)
$PY train.py --smoke               # checks the training loop (~1 min)
tmux new -s switchtse 'bash -c "$PY train.py 2>&1 | tee -a ../../results/switch_tse/train.log"'   # Stage B
$PY evaluate.py --mode clean       # generator with a correct memory (~10 min)
$PY evaluate.py --mode loop        # closed loop, 144 test listens (~40 min); --max_listens 2 for a quick check
$PY diagnose.py                    # diagnosis of the evidence and the closed loops (CPU, ~1 min)
```

Outputs:
- `cache/switch_tse/`: evidence, ECAPA embeddings, latent and Mel statistics.
- `checkpoints/switch_tse/`: `best.pt`, `last.pt` (with the optimizer) and `filter_*.pt`.
- `results/switch_tse/`: `switch_oracle_*`, `test_clean.*`, `test_loop.*` and the logs.

`switch.py --evidence sgad` fits the filter on SGAD's FCTNet margin. It is a reference only: that is a second EEG
encoder, so the system does not use it.

## Method notes

- **Filter.** With two talkers, the (talker, dwell age) posterior is the same as a left/right HSMM. It is computed
  in that frame and read relative to the memory; a commit only relabels "same" and "other". The dwell hazard
  starts from a gamma fit to the training labels (mean 9.8 s) and is then learned. The EEG hazard enters as
  `sigmoid(h0[age] + w_h h(t) + b_h)`. The evidence is a symmetric log-likelihood ratio β·m with no offset, because
  a mono mixture has no side. Fitting uses the BCE of P(left) through the forward recursion on the **validation**
  listens, which NODE_V2 never trained on. θ, the refractory time and γ are chosen on validation.
- **Closed loop.** Blocks of 1 s; each samples the 4 s window that ends at the block's end (block-causal), with a
  50 ms cross-fade.
  - The feedback uses the conditional estimate s_c: ECAPA embeddings a(t) of s_c and b(t) of x − s_c, and the
    NODE_V2 margin of s_c against x − s_c at each 0.25 s step. The margin was checked to reproduce NODE_V2's own
    margin exactly on clean streams.
  - A commit sets c ← b and pauses refreshing for 2 s; otherwise c is refreshed as `norm(0.7 c + 0.3 a)`.
  - The delivered output is `(1 − w) x + w s_c`. Guidance inside the sampler would fall back to a "mixture" that is
    2.3 dB worse than the real one.
- **Generator.** The flow starts at the mixture latent plus noise. Condition dropout (15 %) uses the mixture as the
  target. The training memory is the target talker's ECAPA embedding from a non-overlapping part of the same
  stimulus, with up to 30 % leakage of the other talker. The fusion features F(t) are not used, because NODE_V2's
  fusion probe found no attention information in them.

## Results of the first run (v1; test: 144 listens, 870 attention segments after 4 s, SI-SDR at 8 kHz, mixture 0.07 dB)

**Switching module with a perfect extractor** (`switch_oracle_conv_s0_fs_node.md`): output = (1 − w) mixture +
w memory talker; 5.1 true switches per trial.

| Decision layer | Memory accuracy | Sw-F1 | Switches / trial | Hard SI-SDRi | Gated SI-SDRi |
|---|---|---|---|---|---|
| HSMM, no EEG hazard (baseline) | 50.1 % | 0.000 | 0.0 | +0.29 dB | −0.01 dB |
| stay/switch filter + EEG hazard | 51.6 % | 0.110 | 0.7 | −0.16 dB | +0.23 dB |
| NODE_V2's own tracker (hard) | 54.0 % | 0.324 | 17.8 | −3.81 dB | – |
| true labels | 100 % | 0.987 | 5.3 | +17.01 dB | – |

- **The hazard helps:** it lowers the validation NLL from 0.684 to 0.670 and gets a large weight (w_h = 1.78).
- **The margin barely counts:** its weight is shrunk from 2.4 to 0.45.

**Generator with a correct memory** (`test_clean.md`, `best.pt` at epoch 28):

| w | SI-SDR | SI-SDRi | Correct talker |
|---|---|---|---|
| 0 | −2.28 dB | −2.26 dB | 49.8 % |
| 0.5 | −0.61 dB | −0.59 dB | 80.4 % |
| 1 | −0.52 dB | −0.51 dB | 99.6 % |
| 1.5 | −4.46 dB | −4.45 dB | 99.6 % |

**Closed loop** (`test_loop.md`, `best.pt` at epoch 34, NODE_V2 only):

| Output | SI-SDR | SI-SDRi | Correct talker per segment |
|---|---|---|---|
| hard (w = 1) | −7.75 dB | −7.81 dB | 49.1 % |
| confidence-gated | −0.15 dB | −0.22 dB | – |
| true memory from labels (upper bound of switching) | −0.88 dB | −0.95 dB | 96.4 % |

- The memory switched 0.3 times per trial and followed the attended talker 48.9 % of the time, which is chance.
- The gate kept the output near the mixture: the mean w was 0.15.

**Reading:**
- **The pipeline works end to end with one encoder.**
- **NODE_V2's "which talker" evidence is the main limit.** As a reference only, the same filter with SGAD's margin
  reached 61.8 % memory accuracy and +1.27 dB gated with clean streams.
- **Generator quality is the second limit.** It reaches −0.95 dB even with perfect switching; training was still
  improving, with validation at −0.72 dB at epoch 34.

## Next

1. Strengthen NODE_V2's matcher (the "which talker" evidence); the switching module and the loop stay unchanged.
2. Finish generator training; try more sampling steps and a larger model.
3. Fine-tune the filter on the margins of the generator's own output (they are noisier than clean-stream margins).
