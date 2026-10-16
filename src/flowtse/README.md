# FlowTSE on the attended talker: flow-matching target speaker extraction

This folder implements **FlowTSE** (Navon et al., *FlowTSE: Target Speaker Extraction with Flow
Matching*, Interspeech 2025) on our dataset. The mixture is the sum of the two dichotic channels
(`left + right`); the talker to extract is the one **the subject actually attended**, from the true
179 / 184 attention markers of every listen (subject × EEG trial), turned into segments exactly as
[`../saasdnet`](../saasdnet) does. Training and evaluation use **2 s windows laid from the first
attention marker**; a window's target is the talker attended in it.

The stimuli and the TrialID split are those of [`../diffusion`](../diffusion/README.md) (DiffSpEx), but
DiffSpEx is evaluated with an artificial L, R, L, R target schedule, so its numbers are **not directly
comparable** with these.

```
 clean enrollment of the target talker (4 s, outside the window) ──log mel──┐
                                                                            ▼  [x_e | x_m] along time
 mixture y = left + right (2 s window, 24 kHz) ───────────────log mel──▶ DiT velocity network u_θ(x_t, cond, t)
                                                                            │  32 Euler steps, CFG 2, sway sampling
 x_0 ~ N(0, I) ─────────────────────────────── ODE t = 0 → 1 ──────────────▶ target log mel
                                                                            │
          pretrained Vocos  ──or──  phase-conditioned Vocos (+ mixture STFT) ▼
                                                                       target waveform
```

* [METHOD.md](METHOD.md): the paper, part by part, and where each part lives in the code.
* [EVALUATION.md](EVALUATION.md): the protocol (true attention labels, 2 s windows), the metrics, and
  why mel-based output needs phase-blind ones.

## Run it

```bash
cd src/flowtse                            # every script is run from here
PY=../../.venv/bin/python

$PY data.py                               # DONE once already: cache/flowtse (24 kHz sources, ECAPA, listens)
$PY plots.py --flow                       # flow path / sway schedule figures (no training needed)

$PY train.py                              # FlowTSE training; resumable (Ctrl-C, run again)
$PY train.py --vocoder                    # phase-conditioned vocoder, 5000 steps (~10 min); independent of FlowTSE
$PY plots.py --history                    # training curves

$PY evaluate.py --vocoder phase           # test listens: 2 s windows every 1 s, label-aware overlap-add, per segment
$PY evaluate.py                           # same, pretrained Vocos (phase invented: magnitude metrics)
$PY plots.py --eval test_attended_2s_hop1s_phase test_attended_2s_hop1s_vocos
$PY plots.py --compare test_attended_2s_hop1s_vocos test_attended_2s_hop1s_phase
$PY plots.py --flow --reverse             # ODE trajectories for both targets of one mixture
$PY results.py                            # final_results.csv (paper Table 3 layout) + final_results_detailed.csv
```

The whole pipeline in one go (train, vocoder, both evaluations, CSVs, figures; ~2-3 h):
`bash ../../results/flowtse/run_attended.sh` (log: `results/flowtse/run_attended.log`; `... eval` keeps the trained
models). `run_overlap.sh` runs the evaluations alone, queued until the GPU and 6 GB of RAM are free.

Window-length sweep (the DiT handles any length; the model is trained on 2 s windows):

```bash
for w in 0.5 1 4; do $PY evaluate.py --vocoder phase --win_s $w; done      # hop = half the window
$PY plots.py --compare test_attended_0.5s_hop0.25s_phase test_attended_1s_hop0.5s_phase test_attended_2s_hop1s_phase test_attended_4s_hop2s_phase
```

Other evaluations:

```bash
$PY evaluate.py --subjects S1 S8                    # some subjects only
$PY evaluate.py --enroll_s 2                        # shorter enrollment (1-5 s)
$PY evaluate.py --nfe 16 --cfg 0                    # fewer ODE steps / no guidance
$PY evaluate.py --cfg_null all                      # CFG against the fully unconditional branch
$PY evaluate.py --metric_sr 16000                   # metrics at 16 kHz (wide-band PESQ), not 8 kHz
$PY evaluate.py --max_listens 4 --no_quality        # quick look (own tag, ..._first4)
```

Model size: `train.py --size paper` trains the paper's DiT (22 layers × 1024, 331 M parameters)
instead of the default `small` one (12 × 512, 46 M). See METHOD.md §6.

## Files

| File | Role |
|---|---|
| `config.py` | every setting: paths, paper hyperparameters, window length, splits |
| `data.py` | StimList, dichotic wav loading, 179 / 184 markers → true attention segments per listen (as `../saasdnet`); `python data.py` builds `cache/flowtse/` (24 kHz sources, ECAPA-TDNN embeddings, listens); 2 s windows from the first marker with the attended talker as target: training windows with a 1-5 s enrollment, evaluation windows (every `--hop_s`) with a 4 s enrollment |
| `model.py` | features: log mel (Vocos / F5-TTS), level normalisation, STFT, pretrained Vocos decoding; FlowTSE: DiT velocity network, enrollment / mixture layout and attention mask, CFM loss, ODE sampler with CFG and sway; phase-conditioned Vocos (cross-attention to the mixture STFT, α S_m + β S_p head); extraction: load a checkpoint, mixture + enrollment → waveform |
| `metrics.py` | SI-SDR, magnitude SI-SDR, accuracy, PESQ, STOI, ESTOI; DNSMOS P.835 (OVRL) and P.808 (DNSMOS), the paper's non-intrusive metrics; aggregation of metric rows (`summarize`, `paper_table`) |
| `train.py` | FlowTSE training: AdamW, warm-up, EMA, sampled validation, checkpoints; `--vocoder`: phase-vocoder training (SI-SDR loss) |
| `evaluate.py` | evaluation on every test listen: overlapping 2 s windows (target = attended talker), label-aware overlap-add, scored per true attention segment and per listen against the attended talker; per-subject results, paper metrics, CSV / JSON / wav |
| `results.py` | final numbers: `final_results.csv` (paper Table 3 layout) and `final_results_detailed.csv` |
| `plots.py` | training curves, per-evaluation figures (incl. per subject and per-listen streams with the attention switches), comparisons; `--flow`: the flow path on our data, and the ODE from one mixture under each enrollment |

## Data used

* **Audio**: the 62 dichotic stimuli (channel 0 = left talker, 1 = right talker, so clean references
  exist). The model sees the mixture `left + right` (no level augmentation), at **24 kHz** (the rate of
  the pretrained Vocos; the files are 16 kHz, so the mel bins above 8 kHz are empty).
* **Attention labels**: from each subject's EEG file only the event markers are read. Per listen
  (18 subjects × 60 trials = 1080), a 179 / 184 marker holds until the next one or the trial end, and the
  time before the first marker is dropped (`../saasdnet` `trial_info`; the listens match its
  `cache/meta.pkl` exactly). Every subject has their own switch times.
* **Split** by StimList TrialID, so a stimulus and all its listens sit in one split: val 3, 11, 19, 27,
  35, 43, 51, 59; test 7, 15, 23, 31, 39, 47, 55, 61; train = the other 44 presented stimuli (792
  listens; `mix_100` / `mix_200` were never presented, so they have no labels).
* **Windows**: 2 s, from the first marker of a listen. The window's side is the majority label, its
  purity the fraction carrying it (< 1 when the subject switched inside the window). Training: every
  1 s, purity ≥ 0.8 (as `../saasdnet`), 39,638 windows; evaluation: consecutive (every 2 s), all
  windows, 4,050 on the test split (144 listens).
* **Enrollment**: **clean audio** of the target talker from the same stimulus, never overlapping the
  window: 1-5 s at a random position in training, a 4 s chunk on a 2 s grid in evaluation.

## Outputs

| Where | What |
|---|---|
| `cache/flowtse/` | `sources_24k.npy` (memory-mapped), `meta.npz`, `ecapa_embeddings.npz`, `listens.json` (stimulus + attention segments per listen) |
| `checkpoints/flowtse/` | `last.pt` (resume, with optimizer), `best.pt` (best val mag SI-SDR, EMA weights only), `history.{json,csv}` (`epochNNN.pt` snapshots only if `KEEP_EPOCH_CKPTS` > 0) |
| `checkpoints/flowtse/phase_vocoder/` | `best.pt`, `history.json` |
| `results/flowtse/<tag>/` | `segments.csv` (one row per true attention segment), `summary.json`, `streams.npz`, `wav/` (24 kHz: extracted, attended, mixture per listen), `figs/` |
| `results/flowtse/final_results.csv` | paper Table 3 layout: FlowTSE without / with phase vocoder, PESQ, ESTOI, SI-SDR, OVRL (2 s windows every 1 s, whole test listens) |
| `results/flowtse/final_results_detailed.csv` | every number: both vocoders, every window length evaluated, Mixture / Clean, per window and per listen |
| `results/flowtse/figs/` | `training_curves.png`, `compare.png`, `flow_*.png` |
| `results/flowtse/run_attended.{sh,log}`, `run_overlap.{sh,log}` | the full run / the queued evaluations, and their logs |

`<tag>` = `<split>_attended_<win>s_hop<h>s_<vocoder>` plus any non-default option, e.g.
`test_attended_2s_hop1s_phase` or `test_attended_2s_hop1s_vocos_N16_cfg0_S1-S8`.

## Compute

* DiT (`small`): 46.2 M parameters (DiffSpEx: 38.7 M). Phase vocoder: 31.7 M (13.5 M from Vocos).
* Training: batch 16 (2 s mixture + 1-5 s enrollment, about 7.5 k mel frames), bf16, about 3 GB of
  GPU memory and ~9 steps/s on the 3090. 12 epochs × 2,477 steps ≈ 30 k steps ≈ 1 h.
* Inference: 32 Euler steps, each one batched forward pass of 2 × B (CFG): ~0.39 s per 2 s window at
  batch 1 (~0.1 s with `--nfe 8`), ~0.1 s per window batched.
* Disk: `last.pt` 0.74 GB, `best.pt` (and each optional `epochNNN.pt`) 0.18 GB.

## Extra dependencies

`vocos` (and `encodec`, which it imports) must be installed **without dependencies**, or pip replaces
the CUDA torch build (already done in `.venv`). Vocos weights (`charactr/vocos-mel-24khz`, 52 MB) are
downloaded on first use. ECAPA-TDNN as in `../diffusion`.

```bash
pip install --no-deps vocos==0.1.0 encodec==0.1.1
pip install onnxruntime==1.23.2          # DNSMOS; does not touch torch
```

The DNSMOS models (`sig_bak_ovr.onnx`, `model_v8.onnx`, 1.4 MB) are downloaded from
github.com/microsoft/DNS-Challenge to `checkpoints/flowtse/dnsmos/` on first use.
