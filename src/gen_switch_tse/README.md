# gen_switch_tse: generative EEG-guided TSE with attention switching

Implements the architecture spec "Generative EEG-guided target speaker extraction with attention switching"
(December 2026). The EEG encoder is this code base's **NODE_V2 encoder** (`src/NODE_V2`), loaded from
`checkpoints/NODE_V2/conv_s0_fs/stage2_best.pt` and fine-tuned.

```
mono mixture x = L + R ─► Conv-TasNet ─► s1, s2 ─┐
        │                                        ├─► frozen XLS-R-53 (25 layers, 50 Hz) ─► F_mix, F1, F2
        └────────────────────────────────────────┘
EEG (62 ch, 128 Hz) ─► soft latency shift (±1 s) ─► NODE_V2 encoder ─► [e(t), h(t)] at 50 Hz
   cross-attention (Q = EEG, K = V = F_i, shared, frame t sees t−2 s … t+0.5 s) ─► m1, m2
   causal GRU switch head on [q,m1,m2] and [q,m2,m1] ─► α = a12 − a21 (antisymmetric), p_sw (symmetric)
   gate g = Smooth(σ(α / (τ0 + λ p_sw))), smoothing kernel at p_sw peaks, MC-dropout u(t)
C = g F1 + (1 − g) F2 ─► semantic generator (AR transformer, k-means tokens of XLS-R layer 12)
                      ─► acoustic generator (OT-CFM DiT on DAC latents, conditioned on q, C, F_mix) ─► DAC decoder
```

| Spec item | Code |
|---|---|
| eq. 1 separator | `frontend.ConvTasNet`, PIT SI-SDR (`pit_si_sdr`) |
| eq. 2 frozen SSL + learned layer sum | `frontend.FrozenSSL`, `LayerMix` (one for the gate, one for the generators) |
| eq. 3 latency alignment | `gate.SoftShift` (`ALIGN_AT = "eeg"` on raw EEG as in the spec, or `"feat"`) |
| eq. 4 EEG encoder | NODE_V2 `Encoder` (conv time branch + GRU, hazard head), `gate.build_node_encoder` |
| eqs. 5–7 cross-attention, switch head, soft gate | `gate.CrossAttn`, `SwitchHead`, `SoftGate` |
| eq. 8 gated conditioning | `model.stage2_loss`, `evaluate.generate` |
| eqs. 9–11 semantic tokens, flow matching, codec | `generator.SemanticGen`, `AcousticGen`; `frontend.FrozenDAC` |
| eq. 12 MC-dropout | `gate.mc_uncertainty` |
| losses L_AAD, L_tv-sw, L_smooth, L_sem, L_flow | `gate.gate_losses`, `generator.*.loss` |

Departures from the spec (all in `config.py`):
- **SSL encoder:** XLS-R-53 (multilingual, already cached) instead of WavLM-Large. WavLM is a one-line change but means a 1.2 GB download.
- **No L_ASR:** AASD has no transcripts.
- **Extra loss L_sw:** p_sw gets its own BCE against ±2 s switch triangles, because nothing in the spec supervises it.
- **TV term:** L_tv-sw uses a detached p_sw.
- **R(g):** taken as the squared deviation of g from its ±0.5 s moving average.
- **Training data for stages 0–1:** AASD's own two talkers, remixed. There is no large Mandarin corpus on disk; set `EXTRA_SPEECH_GLOB` to add one.
- **Mamba:** the spec's CNN + Mamba encoder is replaced by NODE_V2 (CNN + GRU), as requested.

## Files

`config.py` · `data.py` (`python data.py`: k-means tokenizer + DAC latent stats, ~3 MB) · `frontend.py` ·
`gate.py` · `generator.py` · `model.py` (`python model.py`: self-test) · `train.py` · `evaluate.py`

## Commands (cd src/gen_switch_tse; PY=../../.venv/bin/python)

```bash
$PY model.py                       # self-test on random weights (~1 min)
$PY data.py                        # ~5 min
$PY train.py --stage 0             # separator
$PY train.py --stage 1             # generators (no EEG)
$PY train.py --stage 2             # EEG branch + gate, generators frozen
$PY train.py --stage 3             # joint fine-tune (add --tune_sep to include the separator)
$PY evaluate.py --oracle_gate      # test split -> results/gen_switch_tse/test_full/
```

Splits: StimList TrialID, val 3, 11, …, 59 and test 7, 15, …, 61 (the same as NODE_V2, switch_tse and flowtse),
labels from `cache/Encoder_NODE/listens.json`. Training crops are fully labelled. Evaluation starts scoring at the first marker.
