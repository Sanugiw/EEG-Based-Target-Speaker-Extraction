# Direct EEG-conditioned latent flow

One mono 16 kHz mixture plus the listener's EEG produce one attended waveform. Inference is one network
evaluation per chunk, with no noise and no sampling loop. Only the middle block is new. The DAC encoder,
12-codebook RVQ, decoder, NODE_V2 features, the causal 64→50 Hz resampler and the conditioner MLP are the
SoloSpeech baseline's, frozen. The fitted conditioner comes from `checkpoints/eeg_diffusion/solospeech/proposed/best_sisdr.pt`,
EMA keys `cond.*`.

```
mixture ─DAC enc─► M (B,1024,T) ─N─► m ──────────────┬──────────────► y_hat = m + v ─N⁻¹─► M + σ·v ─RVQ12─DAC dec─► waveform
EEG ─NODE_V2 (cached)─► resampler+MLP ─► c (B,T,256) │
                 hazard p ─► a = a_min+(a_max−a_min)p │
                 h_n = h_{n-1} + a_n (c_n − h_{n-1}) ─► F_θ(m, t=0, r=1, h): in 1024→256, FiLM, 6 causal TCN (d 1..32), S4D after 3 and 6, head 256→1024 ─► v
```

N is the baseline's target chart (μ, σ from training windows). The loss is an alpha-flow-style interval
objective with an EMA teacher, plus an endpoint MSE, plus the decoded-waveform SI-SDR and MR-STFT through the
real RVQ and decoder (see `losses.py`).

| File | Purpose |
|---|---|
| `config.yaml` | all settings (model, loss weights, alpha schedule, training) |
| `frontend.py` | frozen DAC, conditioner and chart; differentiable decode for the waveform loss |
| `model.py` | `DirectFlow` (sequence `forward`, `forward_chunk` with explicit state), `S4D`, `Smoother` |
| `losses.py` | interval / endpoint / SI-SDR / MR-STFT losses, alpha schedule |
| `data.py` | 4 s windows plus 1 s real past context, same-stimulus listener pairs, the legacy panels |
| `train.py` | training (resumable), smoke and overfit diagnostics |
| `evaluate.py` | panels 96 / 256; real / no / shuffled EEG; matched vs mismatched; continuous listens; examples |
| `stream.py` | waveform streaming (chunks 1/2/4/8, codec lookahead), receptive-field audit, latency |
| `audit.py` | data audit and contamination disclosure |
| `tests/test_flow.py` | unit and GPU checks |

All commands run from the project root.

```bash
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.tests.test_flow          # add --cpu_only without a GPU
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.audit
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id smoke --smoke --resume none
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id overfit8 --overfit 8 --overfit_steps 400
tmux new -s direct_flow 'bash src/eeg_diffusion/direct_eeg_flow/run_main.sh'     # train + val eval + streaming
bash src/eeg_diffusion/direct_eeg_flow/run_main.sh                               # resume (same command)
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id endpoint_only --endpoint_only
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id no_wave --no_waveform
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id bypass --memory bypass
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main --continuous
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.evaluate --run_id main --split test --allow_test   # final only
.venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.stream --run_id main
```

Outputs:
- `checkpoints/eeg_diffusion/direct_eeg_flow/<run>/`: `last.pt` (full state), `best_sisdr.pt`, `epoch_XXXX.pt`,
  `config.yaml`, `training_history.csv`.
- `results/eeg_diffusion/direct_eeg_flow/<run>/<split>_<ckpt>_<weights>/`: `summary.json`, `windows_*.csv`,
  `continuous.csv`, `examples/`.
- `results/eeg_diffusion/direct_eeg_flow/<run>/stream.json`.
