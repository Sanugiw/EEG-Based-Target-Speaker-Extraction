# NODE_V2: causal EEG encoder for later fusion with a single-channel mixture

An EEG encoder designed to be the EEG side of an EEG-guided TSE system whose separator sees only the
**mono mixture** and uses a **cross-attention fusion module**. Two things change from Encoder_NODE:
- the encoder now includes electrode position encoding, spatial attention and a spectral switch branch;
- every decision uses windows of at least **2 s**.

It is evaluated against Encoder_NODE and the other encoders on the same split.

```
EEG 62 ch, 128 Hz (Encoder_NODE's cache: 0.5-32 Hz, z-scored, Euclidean-aligned) -> subject adapter 62x62
 time branch (fast, "which talker")
   per-electrode causal tokenizer (shared multi-res convs, 128 -> 64 Hz)
   + electrode position encoding: xyz -> Fourier features (REVE) + causal conv over 4 scalp neighbours (CBraMod ACPE)
   -> spatial attention across the 62 electrode tokens of each 64 Hz frame (CBraMod's spatial half)
   -> 8 learned pooling queries -> fast GRU -> e(t): 64-d at 64 Hz         = K, V of the future fusion module
 spectral branch (slow, "when does attention switch")
   causal band power (FIR delta/theta/alpha/beta, 1 s average) per electrode
   -> lateralization L = left - right over 27 mirrored pairs (odd under a hemisphere swap), symmetric power S
   -> only mirror-invariant features: u(t)u(t-lag), |u(t)-u(t-lag)| with u = W L (no bias), S changes; lags 0.5/1/2 s
   -> slow GRU -> slow state -> hazard h(t) (switch logit from the EEG alone; sets the fusion temperature)
 heads: matcher (Pearson, lag 0-0.5 s, InfoNCE on 2 s / 4 s windows), tracker (gate every 0.25 s from the 2 s margin),
        fusion probe (mono-mixture log-Mel frames attend to the last 2 s of e(t) -> attended talker's log-Mel)
```

Design constraints, all checked by `python model.py`:
- **Causal:** no output at frame t reads EEG or audio after t, so the encoder can run online in front of a
  streaming separator.
- **Frame rate:** e(t) is at 64 Hz, the frame rate of a 16 kHz STFT with a 250-sample hop. Each mixture frame
  therefore has exactly one EEG frame, and the 2 s attention window is 128 keys.
- **Side-blind:** the spectral branch is exactly invariant to a hemisphere swap, so h(t) can say *when* attention
  moved but not *where*. That matters because a mono mixture has no left or right. The tracker gate also flips
  exactly when the talker streams are swapped.

## Commands (run from this folder)

```bash
cd src/NODE_V2; PY=../../.venv/bin/python
$PY data.py                     # cache/NODE_V2/audio64.npz: mono-mixture / left / right log-Mel at 64 Hz (~90 MB)
$PY model.py                    # self-test: causality, mirror invariance, stream swap (~10 s)
$PY train.py --stage 1 --smoke --fresh       # 2 steps of a stage (use --stage 0..3)

tmux new -s nodev2 'bash src/NODE_V2/run_all.sh'   # from the project root: the full comparison, resumable
$PY results.py                  # -> results/NODE_V2/comparison.md
$PY evaluate.py --run attn_s0 --split test   # one run (latest stage), with mirror / shuffle controls
```

The EEG is not cached again: `data.py` only builds the audio features. EEG, labels and the split come from
`cache/Encoder_NODE/` (build that first with `src/Encoder_NODE/data.py`). The speech features for the matcher are
the shared `cache/audio_feats.npz` (28-band Mel per ear).

## Stages

| Stage | Trains | Loss | Best by (val) |
|---|---|---|---|
| 0 | time branch + forecast head | 3 scalp patches of 5 electrodes zeroed in the input; forecast the next 0.125 s of all 62 electrodes | forecast MSE |
| 1 | time branch, speech tower, matcher | InfoNCE per 2 s / 4 s window: attended vs unattended talker + both talkers >= 4 s away; + 0.1 x forecast | balanced 2 s matching |
| 2 | switch branch, hazard head, tracker (time branch frozen) | gate BCE + 0.5 x switch BCE (tracker) + 0.5 x hazard BCE + 0.05 x smoothness | balanced gate accuracy |
| 3 | fusion probe only (encoder frozen) | MSE to the attended talker's log-Mel from the mono mixture | balanced probe accuracy |

`--time attn|attn_nopos|conv` picks the time branch:
- `conv` is Encoder_NODE's front-end + GRU, retrained here under the 2 s protocol as the baseline.
- `attn_nopos` drops both position terms. Electrodes are then interchangeable except through the subject adapter.

`--switch spec|fs` picks the switch branch. `fs` is Encoder_NODE's slow GRU on the fast state.

`--probe_eeg 0` trains the probe without EEG, which shows what the priors alone give: the louder left talker and gender.

Checkpoints go to `checkpoints/NODE_V2/<run>/stage<k>_{best,last}.pt`. Optimizer state is kept only in `last.pt`.
Results go to `results/NODE_V2/{val,test}_<run>/summary.json`, and logs to `results/NODE_V2/logs/`.

## Side-aware variant (`--side aware`, best attention decoder so far)

The default encoder is side-blind. `--side aware` turns that off in three ways:
- **No side-blind augmentation:** no hemisphere mirroring and no random stream order, so stream 0 is always the
  left ear ([data.py](data.py) `CropDataset`).
- **Ear head:** an `EarHead` ([model.py](model.py)) predicts the attended ear from the signed band-power
  lateralization (left minus right over 27 electrode pairs, delta/theta/alpha/beta, 1 s causal average,
  then a GRU) together with the fast state. It is trained in stage 1 with weight `EAR_W`.
- **Tracker:** it adds the ear evidence to the matching margin.

Recommended configuration: `conv` time branch + `fs` switch branch.

```bash
bash src/NODE_V2/run_side.sh          # from the project root: 3 seeds, stage 1 + 2 + evaluation (~70 min)
# or one seed by hand (cd src/NODE_V2):
$PY train.py --stage 0 --time conv --run conv_pre
$PY train.py --stage 1 --time conv --side aware --seed 0 --run convside_s0 --init ../../checkpoints/NODE_V2/conv_pre/stage0_best.pt
$PY train.py --stage 2 --time conv --switch fs --side aware --seed 0 --run convside_s0_fs \
    --init ../../checkpoints/NODE_V2/convside_s0/stage1_best.pt
$PY evaluate.py --run convside_s0_fs --split test   # controls: mirror, shuffle, nofrontal; also "far from key presses"
```

Test results, mean over 3 seeds (table F of `results/NODE_V2/comparison.md`), side-aware vs side-blind:

| | side-aware | side-blind |
|---|---|---|
| gate accuracy | 66.9 % | 54.7 % |
| attend-right | 66.6 % | 56.2 % |
| ear head alone, 2 s | 72.5 % | – |
| Sw-F1 | 40.4 | 33.4 |
| switch latency | 1.54 s | 1.89 s |
| oracle SI-SDRi | +2.3 dB | −0.2 dB |

The controls point to a genuine lateralized signal:
- **Key presses:** 70.4 % on decisions far from key presses, so it is not reading the button press.
- **Eye movements:** 63.1 % with the frontal electrodes zeroed, so a small part may come from eye movements.
- **Mirrored EEG:** falls to 38.4 %, so it really uses the hemispheres.

Still open: horizontal eye movements (no hEOG was recorded; F7/F8/FT7/FT8 were kept).

With a mono mixture the ear head cannot name the voice. It can say when attention moves to the other side,
which is a switch cue that does not depend on the direction.

Inputs needed (all built by other folders):
- `cache/Encoder_NODE/` (EEG + `listens.json`, from `src/Encoder_NODE/data.py`)
- `cache/audio_feats.npz` (`src/saasdnet/prepare_data.py`)
- `cache/lateral_gat/positions.npy` (electrode positions, used for the stage-0 scalp-patch masking)

## Evaluation

Every metric is computed on whole 60 s trials, after the 2 s warm-up.

| Metric | Meaning |
|---|---|
| `match_{2,4,8}s` | the attended talker's score beats the unattended talker's, non-overlapping windows with purity >= 0.8. Balanced / attend-left / attend-right; attend-right is the honest number. |
| `mismatch_2s` | the attended talker now vs the same talker 20 s away |
| `gate_tracker`, `gate_window` | a decision every 0.25 s from the last 2 s, plus Sw-F1 and latency (SGAD definitions) |
| `hazard_auroc` | h(t) at frames within 1 s of a switch vs frames > 5 s from any switch. EEG only, no talker streams. |
| `probe` | the fusion probe's output is closer to the attended talker than to the unattended one, per 2 s window. Compare with `noeeg_*_probe` and with the shuffled-EEG control. |
| `oracle_tse` | the gate applied to the clean streams, SI-SDR(i) per attention segment |
| controls | `mirror` (hemispheres swapped) and `shuffle` (EEG of another stimulus of the same subject, which should fall to ~50 %) |

`results.py` writes [comparison.md](../../results/NODE_V2/comparison.md) with these tables:
- **A:** the three time branches.
- **B:** time x switch branch, after stage 2.
- **C:** the fusion probe against the no-EEG probe.
- **D:** the earlier encoders on the same split and test listens (Encoder_NODE runs, linear model), read at 2 s.
- **E:** cross-subject left/right encoders (REVE, CBraMod, lateral_gat). These are a different task and split, so
  they are a reference only.

The [EEG-only direction experiment record](../../Docs/AASD_direction_decoding_experiment_record.md#participant-adapter-ablation)
documents the half-second readout and the matched adapter ablation on five unseen-mixture folds.
