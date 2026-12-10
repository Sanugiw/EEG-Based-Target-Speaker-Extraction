# gen_switch_tse: NeuroDAC-Flow (EEG-guided generative TSE with attention switching)

Implements `Docs/NeuroDAC_Flow_extractor_design.pdf` (simple version; detailed one in `Docs/extractor_design/`).
**Idea:** from the mono mixture, a generative model makes **both voices** (lane A and lane B, flow matching on DAC
latents); a small **cleaner** puts the mixture's phase back; the **EEG only chooses** which voice to play, and plays
the mixture when unsure. It is `switch_tse` with these changes:

| | `switch_tse` v2 | here |
|---|---|---|
| generator makes | one voice (the one in memory) | both voices at once (two lanes that attend to each other) |
| voice memory | one ECAPA photo | photo + bank of the last 8 s of that voice's DAC latents (memory attention) |
| after the DAC decoder | fixed post-filter | trained two-voice cleaner (mask on the mixture STFT, A + B = mixture) |
| brain matcher compares | output vs mixture − output | voice A vs voice B |

```
mixture ─► DAC enc ─► two-lane flow-matching DiT (8 Euler steps) ◄── voice memory A / B (photo + 8 s bank)
                          └─► DAC dec ─► cleaner ─► voice A, voice B ─┬─► player: w·(played voice) + (1 − w)·mixture
EEG ─► NODE_V2 (side-blind, frozen) ─► e(t), h(t) ─► matcher(A vs B) ─► stay/switch filter ─┘   (w from P(other))
```

| File | What |
|---|---|
| `config.py` | all settings (paths, split, memory, generator, losses, cleaner, brain side, loop) |
| `data.py` | stimuli (loudness-normalised), photos, full-track latent cache, training crops (`Crops`: man of one stimulus + woman of another, random lane names, spoiled memories) |
| `model.py` | frozen DAC, two-lane generator (`Generator`, `DSBlock`, 162 M parameters, 69.6 M new), flow / sound / "adds up" losses, sampler, `Cleaner` (0.2 M), fixed two-voice mask |
| `eeg.py` | NODE_V2 parts, copied unchanged from `switch_tse/eeg.py` |
| `brain.py` | listens, stay/switch filter state, NODE_V2 margin of A vs B, segment scoring (from `switch_tse`) |
| `train.py` | `--stage gen` (generator) and `--stage cleaner`; resumable; one `EPOCH` line per epoch |
| `evaluate.py` | `--mode clean` (OP1), `--mode loop` (OP2 + OP3 + shuffled-EEG control), `--mode all` |
| `run_all.sh` | everything end to end; each GPU step waits for free GPU memory (`queue_gpu.sh`) |

## Commands (`cd src/gen_switch_tse; PY=../../.venv/bin/python`)

```bash
$PY data.py                                   # cache: photos + stats (copied from switch_tse v2), latents (~0.8 GB)
NDF_DEVICE=cpu $PY train.py --smoke --tiny    # code check on the CPU (small random generator)
$PY train.py --stage gen                      # generator (warm start), resumable
$PY train.py --stage cleaner                  # cache generator outputs, train the cleaner
$PY evaluate.py --mode all                    # test: OP1 clean, then OP2 / OP3 loop
$PY evaluate.py --mode loop --max_stimuli 2 --max_listens 8     # quick loop check
tmux new -d -s ndf 'bash run_all.sh'          # all of the above, queued for GPU memory
```

Outputs: `cache|checkpoints|results/gen_switch_tse/ndf/` (the earlier gen_switch_tse run's files stay in the parent
folders). Results: `results/gen_switch_tse/ndf/test_clean.md|json`, `test_loop.md|json`, `loop_streams.npz`,
logs `run_all.log`; histories `checkpoints/gen_switch_tse/ndf/{gen,cleaner}_history.json`.

## Evaluation (test split, 8 kHz, same protocol as `switch_tse`)

- **OP1, correct memory:** 4 s windows every 2 s of the 8 test stimuli, both voices; memory from clean audio
  (photo from the nearest non-overlapping 3 s, bank = the 8 s before the window). Outputs: generator, fixed mask,
  cleaner; also "photo only" and 16 steps. Directly comparable with `switch_tse`'s `test_clean` (+3.14 dB raw,
  +7.05 dB with its post-filter).
- **Loop:** the voices never depend on the EEG, so the 1 s loop runs once per test stimulus: SepFormer bootstrap
  on 0–4 s, then each second the window [t − 3, t + 1) → both voices → cleaner → A/B name check → newest second →
  memory update when confident. Then for each of the 144 test listens:
  **OP3** EEG decisions (NODE_V2 margin A − B → filter → played voice; hard and gated outputs),
  **OP2** true attention (the slot holding the attended talker), and the **shuffled-EEG control** (EEG of another
  test listen of the same subject). Scored per true attention segment after the first decision.

## Departures from the design (first implementation)

- **No AISHELL-1 pretraining yet** (design step 4): ~15 GB download and speaker exclusion; the disk is nearly full.
  Training uses the 46 AASD training stimuli with cross-stimulus remixing.
- **Warm start:** the lanes start from the first `switch_tse` v2 generator that exists (`C.INIT_CANDIDATES`:
  `refine_best.pt`, `best.pt`, `memgen_best.pt`; all trained on the same training stimuli), loading every tensor
  whose shape matches. `refine_best.pt` and `best.pt` were deleted on 10 Dec 2026 (18:30), so the run uses
  `memgen_best.pt`: the same network with a DAC-latent memory pooling instead of the photo projection, which then
  starts at zero and is learned. The new cross-lane and memory attention start switched off (zero adaLN gates).
  This keeps its block design (GELU MLP, width 640, 12 blocks) instead of the PDF's 512-wide GEGLU starting point.
- **Brain side not refitted** (design step D): the stay/switch filter and thresholds are `switch_tse`'s, fitted on
  the validation listens with margins of the clean talkers (`LOOP_RUN = node_pretrained`, chosen there on validation).
- Guidance fixed at w = 1 (best in `switch_tse`), so no unconditional pass when sampling.
