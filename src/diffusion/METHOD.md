# Method: DiffSpEx, from the paper to this code

## 1. The idea in one paragraph

A discriminative extractor learns a mask. DiffSpEx is instead **generative**. It defines a
stochastic process that starts at the clean target spectrogram `x0` and drifts towards the
mixture `y` while noise is added. A neural network learns the **score** (the gradient of the
log-density) of every intermediate state. At test time, the process is run **backwards**, starting
from a noisy version of the mixture. Which talker comes out is decided by conditioning the score
network on a **speaker embedding `e_ts`** of the wanted talker. The paper uses ECAPA-TDNN, 192-d.

![forward process](../../results/diffusion/figs/sde_forward.png)

## 2. Features: compressed complex STFT (Eq. 4), `spec.py`

`c̃ = β |c|^α e^{i∠c}` with α = 0.5 and β = 0.15. The amplitude compression lifts quiet
high-frequency content, and β keeps magnitudes roughly in [0, 1].
STFT at 8 kHz: n_fft = 254 (→ **128 bins**), hop 64, √Hann window. A 2 s window has 251 frames,
zero-padded to **256** (2.048 s, exactly the paper's input size) and cropped after the inverse.
Both waveforms are divided by the peak of the mixture first, as in SGMSE+.
Real and imaginary parts are channels, so the network input `(x_t, y)` is **4 × 128 × 256**.

## 3. The SDE: Ornstein-Uhlenbeck Variance Exploding (Eqs. 5–8), `sde.py`

| | Equation | Code |
|---|---|---|
| forward SDE | `dx = γ (y − x) dt + g(t) dw` | `OUVESDE` |
| diffusion coefficient | `g(t) = σmin (σmax/σmin)^t √(2 log(σmax/σmin))` | `OUVESDE.g` |
| marginal mean | `μ = e^{−γt} x0 + (1 − e^{−γt}) y` | `OUVESDE.mean` |
| marginal variance | `σ(t)² = σmin² ((σmax/σmin)^{2t} − e^{−2γt}) log(σmax/σmin) / (γ + log(σmax/σmin))` | `OUVESDE.std` |
| sample x_t (Eq. 9) | `x_t = μ + σ(t) z` | `OUVESDE.perturb` |

Paper values: γ = 2, σmin = 0.05, σmax = 0.5; t ∈ [0.03, 1].
At t = 1 the mean is still 0.14 x0 + 0.86 y, not exactly y. The reverse process starts from
`N(y, σ(1)²)`, a small "prior mismatch" that is inherent to OUVE.

![schedule](../../results/diffusion/figs/sde_schedule.png)

## 4. The reverse process (Eq. 10) and the sampler, `sde.sample`

`dx = [γ (y − x) − g(t)² s_θ(x, y, t, e_ts)] dt + g(t) dw`, integrated from t = 1 to 0 with the
paper's **predictor-corrector** sampler, N = 30 steps:

* **corrector**: one annealed-Langevin step, `x ← x + ε s_θ + √(2ε) z` with `ε = 2 (r σ(t))²`, r = 0.5
* **predictor**: one reverse Euler-Maruyama step of Eq. 10

Each step uses 2 network evaluations, so a window costs 60. The output is the final mean (no noise
added at the last step).

## 5. Score network (Sec. 4.3, Fig. 2), `model.py`

NCSN++-style U-Net: 4 levels (channel multipliers 1, 2, 2, 2 × 128), 2 ResNet blocks per level,
BigGAN-style down/up-sampling ResNet blocks, 2 middle blocks, **no attention**, skip connections.
That is **38.7 M parameters** (paper: 37.7 M).

**Conditioning, as in Fig. 2.**
* `t` → Gaussian Fourier features → Linear → Swish → Linear → `e_t` (512-d)
* `e_ts` (192-d) → Linear → Swish → Linear → `e_spk` (512-d)
* Each ResNet block projects **one** of the two embeddings to its channel count and adds it as a
  bias after its first convolution. The choice **alternates** from block to block:
  e_t, e_spk, e_t, …

**Loss (Eq. 11).** The network predicts the noise `ẑ`, and the score is `s = −ẑ / σ(t)`. The loss
`|ẑ − z|²` is Eq. 11 multiplied by σ(t)². This is the weighting SGMSE+ (the paper's reference
implementation, `err = score·σ + z`) actually trains with; the unweighted form explodes for small σ.

## 6. Speaker embedding, `prepare_data.py` and `dataset.Store.enrollment`

ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, frozen, 16 kHz) is applied to **clean** audio of
the target talker, i.e. one channel of the dichotic file. For each stimulus and side we embed
4 s chunks every 2 s (29 per talker) and L2-normalise them. A window is conditioned on:

* `chunk` (default, also used in training): one random chunk **that does not overlap the window**.
  This is the paper's "random sample of the clean signal" and avoids leaking the answer.
* `mean`: the mean of all non-overlapping chunks, close to the paper's "60s" embedding with more context.
* `full`: the whole 60 s, including the window. This leaks the answer and is only a diagnostic.

## 7. Training (Sec. 4.4), `train.py`

| | Paper | Here |
|---|---|---|
| data | WSJ0-2mix, 30 h, 8 kHz | 46 dichotic stimuli (46 min), 8 kHz, random 2 s crops |
| target | first speaker | **random side per crop** (left or right), so both are learned |
| mixture | WSJ0-2mix (0–5 dB) | left + right; interferer gain ±5 dB random (augmentation) |
| optimiser | Adam 5e-4, 2000 warm-up steps | same |
| batch | 48 | 4 × 12 accumulation = 48 |
| length | 1000 epochs, 250 h | 150 × 200 steps by default (adjust) |
| model selection | SI-SDR on 100 val samples | SI-SDR on 48 fixed val windows (alternating L/R), EMA weights |

EMA (0.999) weights are used for validation and evaluation, as in SGMSE+.

## 8. What is different from the paper, and why

1. **Short windows with alternating targets.** The paper extracts one fixed speaker per utterance.
   Here every 2 s window has its own target, which is the setting of attention switching. The paper's
   input is already 2.048 s, so 2 s windows need no architectural change.
2. **Dataset.** Two talkers per stimulus on separate ears, so the references are exact. The L/R
   ECAPA cosine is 0.15–0.31 for every stimulus. That is the paper's "hard" regime (> 0.15, Fig. 3)
   for all of them, so the similarity plots split at the median instead.
3. **Left is louder** in most stimuli (about 3 dB). An extractor that "copies the mixture" would look
   right whenever the target is left. Every result is therefore reported per side, next to the
   mixture-loudness baseline.
4. **No FIR up/down-sampling filters** (optional in the paper). Average-pool and nearest-neighbour
   upsampling are used instead.
5. **No personalised fine-tuning (P-DiffSpEx).** It could be added by fine-tuning `best.pt` on one
   talker for about 15 epochs at the same LR.
