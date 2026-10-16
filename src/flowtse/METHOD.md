# Method: FlowTSE, from the paper to this code

## 1. The idea in one paragraph

DiffSpEx (`../diffusion`) runs a stochastic process on the complex STFT and conditions a U-Net on
an ECAPA speaker embedding. FlowTSE is simpler on both counts. It generates the target's **log mel
spectrogram** with **conditional flow matching**: a straight path from Gaussian noise `x0` to the
clean target mel `x1`, whose constant velocity `x1 − x0` a transformer learns to predict. It is told
which talker to extract by an **enrollment recording**, not a pretrained embedding: the enrollment
mel is concatenated with the mixture mel along time, and attention reads the speaker from it. A
vocoder turns the mel into a waveform.

![flow path](../../results/flowtse/figs/flow_path.png)

## 2. Features, `model.py`

| | Paper (Sec. 4.1) | Code |
|---|---|---|
| mel | 100-d log mel filterbank, 24 kHz, hop 256 (= Vocos) | `log_mel`: n_fft 1024, magnitude mel, `log(clamp(mel, 1e-5))` as F5-TTS |
| frames | | centred: a window of N samples has N // 256 + 1 frames (2 s → 188) |
| level | (F5-TTS scales prompts to RMS 0.1) | each mixture window → RMS 0.1, **same gain** on its target; each enrollment → RMS 0.1 on its own |

The 16 kHz stimuli are resampled to 24 kHz once (`data.py`), so the top ~14 mel bins
(above 8 kHz) are always at the floor. The model learns that immediately.

## 3. Flow matching (Sec. 3.1, Eq. 1), `model.py`

| | Equation | Code |
|---|---|---|
| path | `x_t = (1 − t) x0 + t x1`, `x0 ~ N(0, I)` | `FlowTSE.loss` |
| loss | `E ‖u_θ(x_t) − (x1 − x0)‖²`, `t ~ U[0, 1]` | `FlowTSE.loss` (mixture frames only) |
| inference | integrate `dx/dt = u_θ` from t = 0 to 1 | `FlowTSE.sample`: Euler, NFE = 32 |
| sway sampling [F5] | `t ← t + s (cos(πt/2) − 1 + t)`, s = −1 | `sway_times` |
| CFG | `v = v_cond + w (v_cond − v_null)`, w = 2 | `FlowTSE.sample` |

![schedule](../../results/flowtse/figs/flow_schedule.png)

Sway sampling with s = −1 spends most steps near t = 0, where the coarse structure (and so the
talker) is decided.

## 4. Conditioning and layout (Sec. 3.2, Fig. 1), `FlowTSE.assemble`

```
position   | pad … pad | enrollment x_e (t_e frames) | mixture x_m (t_m frames) |
cond       |     0     |      mel(enrollment)        |       mel(mixture)       |
x1         |     0     |      mel(enrollment)        |   mel(target talker)     |
x_t        |          (1 − t) x0 + t x1 over every position                     |
```

* Input per frame: `concat(x_t, cond)` (200-d) → Linear → DiT. Output: velocity per frame.
* The loss covers the mixture frames only. The enrollment part is "masked", and the generated
  enrollment frames are discarded at inference.
* **Attention mask**: mixture tokens attend to enrollment and mixture tokens. Enrollment tokens
  attend only to enrollment tokens (paper: "mixed tokens attend to the enrollment tokens, but not the
  other way around"). The convolutional position embedding is also run per segment, so enrollment
  tokens never see the mixture. Verified: perturbing the mixture changes enrollment-token outputs by
  exactly 0.
* Examples are **left-padded**, so the mixture is always the last t_m positions. With rotary
  positions and per-segment convolutions the padding provably changes nothing (verified to 1e-15 in
  float64).

## 5. Classifier-free guidance

The paper uses CFG strength 2 but does not say which condition is dropped. Training drops, per example,

* the **enrollment** with p = 0.2 (`P_DROP_ENROLL`): the model must then extract "some" talker from
  the mixture alone;
* **every** condition with p = 0.1 (`P_DROP_ALL`): unconditional speech.

At inference `CFG_NULL = "enroll"` (default) guides away from the enrollment-free prediction. That
amplifies exactly the speaker-specific part of the velocity, which is what picks the left or right
talker. `--cfg_null all` uses the unconditional branch instead, as F5-TTS does.

## 6. Velocity network (DiT, Sec. 3.2), `model.DiT`

F5-TTS's DiT (the paper's ref. [19]) with every text input removed:

* time `t` → sinusoidal (×1000) → MLP → `temb`
* input Linear + convolutional position embedding (2 × grouped Conv1d k = 31 + Mish), residual
* N × DiT block: adaLN-zero(temb) → self-attention with rotary position embedding → adaLN-zero(temb)
  → GELU feed-forward; modulations and the output layer are zero-initialised
* final adaLN + Linear → 100 mel bins
* plus a learned **segment embedding** (enrollment / mixture), not in the paper (`SEGMENT_EMB`).

| | dim | layers | heads | FFN | parameters |
|---|---|---|---|---|---|
| paper (`--size paper`) | 1024 | 22 | 16 | 2048 | 331 M |
| default (`small`) | 512 | 12 | 8 | 1024 | 46 M |

The paper's size is meant for 460 h of LibriSpeech. We have 44 min of distinct training audio, so the
default is a DiT of about DiffSpEx's size (38.7 M). `--size paper` is one flag away.

## 7. Training, `train.py`

| | Paper | Here |
|---|---|---|
| data | LibriSpeech 460 h + WHAM! noise, 2 random speakers, SNR U[−5, 5] | 792 listens of 44 stimuli (18 subjects): 2 s windows from the first attention marker every 1 s, label purity ≥ 0.8 (39,638 windows); target = the attended talker; mixture exactly left + right, no noise |
| enrollment | 1-5 s, another utterance of the target | 1-5 s of the target talker elsewhere in the same stimulus |
| optimiser | AdamW, peak 1e-4 | same; 2000 warm-up steps, then constant |
| batch | 11 k frames | 16 windows ≈ 7.5 k frames |
| length | 100 epochs | 12 epochs, one pass over every window each (≈ 30 k steps) |
| selection | — | sampled validation (48 val windows, true attention labels, pretrained Vocos), magnitude SI-SDR, EMA weights |

## 8. Phase-conditioned vocoder (Sec. 3.3), `model.PhaseVocoder`, `train.py --vocoder`

A mel has no phase, so pretrained Vocos produces a waveform that sounds right but is not aligned with
the reference. Its SI-SDR is about −20 dB even on the **clean** target mel (paper Table 3: −25.6 dB).
The paper's fix, implemented here:

* the pretrained Vocos backbone, with **cross-attention** after each ConvNeXt block: mel frames
  (queries) attend to tokens of the mixture STFT (`[log|S_m|, cos∠S_m, sin∠S_m]` → Conv1d → 2
  ConvNeXt blocks). Rotary positions and a ±8-frame band align frame t with mixture frame t.
* head: the pretrained magnitude/phase projection gives `S_p`. A new projection gives per-bin complex
  `α, β`, and the output is **`α ⊙ S_m + β ⊙ S_p`** → iSTFT.
* zero-initialised new outputs with α = 0, β = 1, so step 0 **is** the pretrained Vocos (verified to
  be bit-identical).
* trained alone on (clean target mel, mixture STFT) → target, loss −SI-SDR, 5000 steps.

In a 600-step test the val SI-SDR from clean mels went −22.6 → +10.9 dB (paper: 10.8 dB after 5000
steps). At test time it is fed FlowTSE's generated mel, so expect less than that upper bound.

## 9. What is different from the paper, and why

1. **Short windows following the subject's attention**: the target of each 2 s window is the talker the
   subject attended there (true 179 / 184 labels, segments as `../saasdnet`).
2. **Dataset**: two talkers per stimulus, no noise, 44 min of training audio, enrollment from the same
   stimulus. The model is smaller (§6).
3. **CFG dropping** is unspecified in the paper. We drop the enrollment or everything (§5).
4. **Segment embedding** added. **Per-segment convolutional position embedding** enforces the paper's
   one-way attention rule exactly (F5's single convolution would leak mixture frames into the
   enrollment near the boundary).
5. **Metrics**: the paper drops SI-SDR for mel-based output. Our protocol needs a "which talker came
   out" test, so we use a phase-blind one (EVALUATION.md). WER is not computed.
