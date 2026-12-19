# switch_tse: EEG-guided generative TSE with the switching module inside the TSE block

Implementation of `Docs/TSE_switching_module.pdf`. The generator outputs only the attended talker, and a
switching module decides at every step whether the listener still attends the talker in memory.
**One EEG encoder:** NODE_V2 gives both the switch hazard h(t) and the matching margin m(t). The pipeline uses its
own adapted copy (`eeg.py`) with NODE_V2's trained weights; Stage 1 fine-tunes only that copy.

```
EEG ──► NODE_V2 encoder (frozen) ── hazard h(t) ─────────────────────────────┐
                                └─ e(t) ─► NODE_V2 matcher: m(t) = r(e, ŝ) − r(e, x − ŝ)
                                                                             ▼
                          stay/switch semi-Markov filter ─► P(other) ─► talker memory c(t): DAC latents of 3 s
                                                │ w(t) = (1 − 2 P(other))₊^γ        │
mixture x ─► DAC enc ─► flow-matching generator ◄────────────────────────────────────┘
                                └─► DAC dec ─► learned refiner ─► s_c ─► output (1 − w) x + w s_c;
                                                                  s_c and x − s_c fed back (memory, margin)
```

| File | Stage |
|---|---|
| `config.py` | all settings (paths, split, filter, generator, training, evaluation) |
| `eeg.py` | this folder's adapted copy of the NODE_V2 parts it uses (encoder of the `conv`/`fs` run, speech tower, matcher) + EEG store and decision grid; loads NODE_V2's trained weights (reproduces its margins within 1e-4). `src/NODE_V2` is neither imported nor changed |
| `evidence.py` | evidence of the copy before Stage 1 (comparison) and SGAD's (outside reference only) |
| `diagnose.py` | why the closed loop stays at chance: evidence AUC per split, longer averaging, per subject, hazard, switch-aligned accumulation, closed-loop segment costs -> `diagnosis.md/.json` (CPU, ~1 min) |
| `linmatch.py` | linear voice matcher head on the side-aware encoder (frozen): train, export evidence in sidemap.py's format -> `linmatch.md/.json` (no-go: test AUC 0.551) |
| `refiner.py` | learned refiner replacing the fixed post-filter, conditioned on the pooled DAC memory: cache generator outputs, train with -SI-SDR, test -> `test_clean_refiner_dac.md/.json` |
| `memgen.py` | Stage 2, the generator: the talker memory is DAC latents of 3 s, read by a learned pooling (`model.MemPool`); train (warm start from `memgen_best.pt`), `--eval` with a correct memory |
| `switch.py` | the switching module: filter, talker memory, guidance weight; fitted on val, tested with a perfect extractor |
| `data.py` | stimuli (loudness-normalised), DAC latent statistics, Mel features for Stage 1 |
| `model.py` | frozen DAC, the flow-matching generator with its memory pooling, guided sampling, fixed post-filter |
| `switching.py` | Stage 1: trains NODE_V2's speech tower / matcher / heads + the filter with the switching loss; exports evidence |
| `train.py` | runs the three stages in order: switching (`switching.py`), generator (`memgen.py`), refiner (`refiner.py`); resumable |
| `report/` | `make_report.py` builds `Docs/TSE_switching_module.pdf` (design + results, filled from `results/switch_tse/v2/*.json`; run with `~/.venvs/docs/bin/python`), `diagram.py` the block diagram, `watch_report.sh` rebuilds the PDF when results change |
| `run_version2.sh` | version 2 end to end: memgen fine-tuning -> refiner -> closed loop with the refiner -> diagnosis -> report; `queue_gpu.sh` holds each GPU step until the GPU has room |
| `evaluate.py` | closed loop on the 144 whole test listens (hard, gated, fixed post-filter, `--refiner`, oracle memory) |

## Version 2 (final system)

Outputs go to `cache|checkpoints|results/switch_tse/v2/`. Changes from version 1 (the first run):

| Change | Why (version 1 analysis) |
|---|---|
| Loudness normalisation: both talkers to −28 dB active level, mixture re-made (`data.py`) | the left talker is louder in 49/60 files; it steered the memory and the evidence |
| Neutral start: probe extraction of [0, 4) s, the memory starts as one of the two talkers at random | version 1 started from the mixture and locked onto the louder left talker |
| Generator 94 M parameters (12 × 640), waveform loss through the frozen DAC decoder, 8 Euler steps (chosen on val) | version 1 stayed below the mixture even with the true memory |
| DAC-only talker memory (`memgen.py`): DAC latents of 3 s read by a learned pooling | one audio encoder-decoder pair (version 1 used a separate speaker encoder, ECAPA-TDNN; its code was removed on 2026-12-11) |
| Learned refiner (`refiner.py`): complex mask on the mixture STFT, conditioned on the pooled memory | DAC alone caps SI-SDR at ~+6.8 dB |
| Stage 1 switching training (`switching.py`); the loop uses the evidence with the lower val NLL | Stage 1 overfitted, so the NODE_V2 copy as loaded is used |

```bash
tmux new -d -s switchtse_v2 'bash run_version2.sh'     # memgen -> refiner -> closed loop -> diagnosis -> report
```

## Commands (run from this folder)

```bash
cd src/switch_tse; PY=../../.venv/bin/python
$PY evidence.py                    # NODE_V2 margin + hazard for all 1080 listens (~1 min)
$PY switch.py                      # fit the switching module on val, test with a perfect extractor (~5 min)
$PY data.py                        # DAC latent stats + Mel features (~3 min)
$PY train.py --smoke               # checks the three training loops
$PY train.py --stage generator     # or: $PY memgen.py   (GPU, ~8 min per epoch while the GPU is shared)
$PY memgen.py --eval               # generator with a correct memory -> test_clean_memgen.*
$PY refiner.py --cache && $PY refiner.py && $PY refiner.py --eval   # learned refiner -> test_clean_refiner_dac.*
$PY evaluate.py --refiner          # closed loop, 144 test listens (~1 h); --max_listens 2 for a quick check
$PY diagnose.py --loop test_loop_memgen_best_dacmem_refiner.json   # diagnosis (CPU, ~1 min)
```

Outputs (all under `v2/`):
- `cache/switch_tse/v2/`: evidence, latent and Mel statistics, refiner caches.
- `checkpoints/switch_tse/v2/`: `memgen_best.pt` (generator), `refiner_dac_best.pt`, `filter_*.pt`, `switch_best.pt`;
  `*_last.pt` (with the optimizer) only while a training runs.
- `results/switch_tse/v2/`: `switch_oracle_*`, `test_clean_refiner_dac.*`, `test_loop_memgen_best_dacmem_refiner.*`,
  `diagnosis.*` and the logs.

`switch.py --evidence sgad` fits the filter on SGAD's FCTNet margin. It is a reference only: that is a second EEG
encoder, so the system does not use it.

## Evaluate at the released talker levels

Set `SWITCH_TSE_NORMALIZE=0` to use the original talker gains for the mixture, matching evidence, and references.
The setting selects `v2_no_loudness/` under each of `cache/`, `checkpoints/`, and `results/`. To test how the
existing v2 generator and refiner handle that input, reuse their checkpoints and DAC latent statistics. Rebuild
the Mel features from the released audio and refit the switch filter on the validation listens.

```bash
cd src/switch_tse
export SWITCH_TSE_NORMALIZE=0
PY=../../.venv/bin/python
ckpt=../../checkpoints/switch_tse
cache=../../cache/switch_tse
mkdir -p "$ckpt/v2_no_loudness" "$cache/v2_no_loudness"
cp -n "$ckpt/v2/"{memgen_best,refiner_dac_best}.pt "$ckpt/v2_no_loudness/"
cp -n "$cache/v2/latent_stats.npz" "$cache/v2_no_loudness/"
"$PY" data.py --part mel
"$PY" evidence.py --device cpu
"$PY" switch.py --run node_pretrained --evidence node
"$PY" refiner.py --eval
"$PY" evaluate.py --refiner
"$PY" diagnose.py --runs node_pretrained --loop test_loop_memgen_best_dacmem_refiner.json
```

Use `refiner.py --eval --eval-batch-size 4` and `evaluate.py --refiner --batch-size 4` if GPU memory is limited.
Batch size changes the assignment of the sampler's seeded noise to examples.

## Method notes

- **Filter.** With two talkers, the (talker, dwell age) posterior is the same as a left/right HSMM. It is computed
  in that frame and read relative to the memory; a commit only relabels "same" and "other". The dwell hazard
  starts from a gamma fit to the training labels (mean 9.8 s) and is then learned. The EEG hazard enters as
  `sigmoid(h0[age] + w_h h(t) + b_h)`. The evidence is a symmetric log-likelihood ratio β·m with no offset, because
  a mono mixture has no side. Fitting uses the BCE of P(left) through the forward recursion on the **validation**
  listens, which NODE_V2 never trained on. θ, the refractory time and γ are chosen on validation.
- **Closed loop.** Blocks of 1 s; each samples the 4 s window that ends at the block's end (block-causal), with a
  50 ms cross-fade.
  - The feedback uses the conditional estimate s_c: the NODE_V2 margin of s_c against x − s_c at each 0.25 s step
    (checked to reproduce NODE_V2's own margin exactly on clean streams).
  - Memory: while staying, c = DAC latents of the last 3 s of s_c; a commit sets c to the last 3 s of x − s_c and
    pauses refreshing for 2 s.
  - The delivered output is `(1 − w) x + w s_c`. Guidance inside the sampler would fall back to a "mixture" that is
    2.3 dB worse than the real one.
- **Generator.** The flow starts at the mixture latent plus noise. Condition dropout (15 %) uses the mixture as the
  target. The training memory is 3 s of the target talker from a non-overlapping part of the same stimulus, with
  up to 30 % of the other talker leaked in, DAC-encoded and read by the pooling. The fusion features F(t) are not used, because NODE_V2's
  fusion probe found no attention information in them.

## Results of version 2 (test: 144 listens, 870 attention segments after 4 s, SI-SDR at 8 kHz)

**Correct memory, 4 s test windows** (`test_clean_refiner_dac.md`, 464 windows, mixture −0.01 dB):

| Output | SI-SDRi | STOI | PESQ | Right talker |
|---|---|---|---|---|
| generator (`memgen_best.pt`) | +0.91 dB | 0.666 | 1.76 | 93.8 % |
| + fixed post-filter | +4.51 dB | 0.719 | 2.06 | 94.0 % |
| + learned refiner | **+10.46 dB** | 0.807 | 2.68 | 99.4 % |

**Closed loop** (`test_loop_memgen_best_dacmem_refiner.md`, mixture 0.08 dB):

| Output | SI-SDRi | STOI | PESQ | Right talker |
|---|---|---|---|---|
| hard (w = 1) | −8.15 dB | 0.438 | 1.46 | 49.7 % |
| hard + learned refiner | −5.40 dB | 0.516 | 1.90 | 49.3 % |
| gated | −0.13 dB | 0.666 | 1.75 | – |
| true memory + fixed post-filter | +2.90 dB | 0.692 | 1.84 | 96.7 % |
| true memory + learned refiner | **+7.04 dB** | 0.785 | 2.37 | 98.9 % |

- **Extraction works; switching does not.** Memory accuracy 49.6 % (chance); 1.3 commits per trial against 5.1 true
  switches, 1.0 of them false. With the refiner a right segment gains +9.4 dB and a wrong one costs −20.0 dB, so
  hard output needs ~68 % memory accuracy to beat the mixture (94 % without the refiner); the gate keeps w low
  (0.14) and the output near the mixture.
- **Why** (`diagnosis.md`): NODE_V2's matching evidence has AUC 0.75 on training stimuli but 0.55 on test stimuli;
  the hazard (AUC 0.755) is better. With the true switch times, accumulating the evidence over each attention state
  reaches only 65.8 %.
- The generator's fine-tuning with the DAC memory was unstable (validation +1.43 dB at the best epoch, 10).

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

1. Better "which talker" evidence on unseen stimuli (the matcher generalises poorly: AUC 0.75 train, 0.55 test);
   until then generator or refiner gains cannot reach the closed-loop output.
2. Use the hazard more: switch-aligned accumulation of the evidence between detected switches.
3. A steadier generator fine-tuning (lower pooling learning rate, validation every epoch).
