# fctside: side-aware FCTNet-style EEG encoder for switch_tse's Option A

switch_tse's Option A (mono mixture, `src/switch_tse/sidemap.py`) needs three signals from **one** EEG encoder:
the attended **ear**, a **voice matcher** (does the EEG follow voice A or voice B) and a switch **hazard**. With the
side-aware NODE_V2 run (`convside_s0_fs`) the ear is strong (70 % per 0.25 s) but the voice matcher is near chance
(53.5 % per 2 s on loudness-normalised streams), so the side map (which voice is on which side) never locks: 51.8 %
with a perfect extractor, against 70.8 % / +4.5 dB if the map were known (`results/switch_tse/v2/sidemap_oracle.md`).
This folder tests whether an FCTNet-style encoder (the encoder of SGAD, `src/sgad`) gives a stronger voice matcher.

```
EEG (62 ch, 128 Hz) ─► subject adapter ─► 4 causal FIR sub-bands ─► FA (band weights) ─► CA (channel weights from
the last 1 s of variance) ─► 3 causal temporal convs (128 → 64 Hz) ─► causal self-attention (last 2 s) ─► trunk z(t)
   z(t) ─► e(t) ─► matcher (windowed Pearson with the speech tower's embedding of each talker, lags 0–0.5 s)
   z(t) + signed left − right band power ─► ear head (attended ear)
   z(t) (detached) ─► slow GRU ─► switch hazard
```

| File | Stage |
|---|---|
| `config.py` | paths, split / grid (= NODE_V2, switch_tse), encoder, training |
| `data.py` | listens, EEG (`cache/Encoder_NODE`), loudness-normalised Mel (`cache/switch_tse/v2/mel_norm.npz`), crops |
| `model.py` | encoder, ear / hazard heads, speech tower, matcher, losses; `python model.py` checks causality |
| `train.py` | one-stage training, resumable; best.pt = best validation matching accuracy |
| `evaluate.py` | test metrics (normal + mirrored EEG, vs convside) and the evidence file for `sidemap.py` |
| `run.sh` | the whole run, each GPU step queued on free GPU memory |

**Fair comparison with convside:** NODE_V2's losses (InfoNCE matching with 4 logits, ear BCE 0.5, hazard BCE 0.5 on
±5 s switch triangles), the same split, grid and EEG cache; only the encoder differs, plus two fixes that keep the
matcher honest in a mono mixture: **loudness-normalised** speech and **random stream swaps** (the stream label flips,
the ear label does not). convside was trained on the original audio with the streams in left / right order.
**Check:** with mirrored EEG the matcher must not drop (it must not use the side); the ear head should flip.

Differences from SGAD's FCTNet: causal (streaming), a time-resolved e(t) instead of one mean vector per 1 s window
(the closed loop scores the generator output vs the remainder every 0.25 s), 4 sub-bands (the cache is 0.5–32 Hz),
extra ear and hazard heads, dropout 0.3.

```bash
cd src/fctside; PY=../../.venv/bin/python
$PY model.py                 # causality check (CPU)
$PY train.py --smoke         # ~1 min
tmux new -d -s fctside 'bash run.sh 2>&1 | tee -a ../../results/fctside/run.log'   # train -> evaluate -> sidemap
```

Outputs: `checkpoints/fctside/{best,last}.pt`, `history.json`; `results/fctside/test_metrics.{md,json}`, `run.log`;
`cache/fctside/evidence_fctside.npz`; the Option A test in `results/switch_tse/v2/sidemap_fctside_oracle.{md,json}`.
