# Two EEG-guided speech extraction models, explained simply

*Reference notes, 8 December 2026. Covers `src/eeg_diffusion/solospeech` ("Model 1") and `src/switch_tse` ("Model 2").
Detailed sources: `src/eeg_diffusion/docs/encoders.pdf`, `Docs/TSE_switching_module.docx`, and each folder's README.*

---

## 1. The task

Two people talk at the same time. Call them **Anna** and **Ben**. A listener hears both and pays attention to one
of them, and switches between them about 5 times per minute. We record the listener's brain activity (62-channel EEG).

**Goal:** from the **mono mixture** (Anna + Ben in one channel) and the **EEG**, play back **only the voice the
listener is attending to**, and follow them when they switch.

What makes it hard:

- The mixture is mono, so there is no "left" or "right" in the audio, only two voices.
- The EEG is a weak, noisy signal. On its own it says which talker is attended only slightly better than chance.
- At test time no clean recording of either talker is available.

---

## 2. The shared building blocks

Both models are built from the same pretrained parts. Most of them are frozen (not trained further).

| Block | What goes in | What comes out | Job, in plain words | Trained here? |
|---|---|---|---|---|
| **NODE_V2** (EEG encoder) | 62-channel EEG, 128 Hz | **e(t)**: 64 numbers, 64 times per second<br>**h(t)**: "is attention switching now?" (hazard)<br>**ear**: "left or right ear?" (side-aware version only) | Reads the brain | No (frozen) |
| **DAC** (audio codec) | 16 kHz audio | 1024 numbers, 50 times per second ("latents") | Encoder: audio to compact numbers. Decoder: numbers back to audio. It cannot separate voices by itself. | No (frozen) |
| **ECAPA-TDNN** (speaker model) | 3 s of audio | one list of 192 numbers (a "voice photo") | Describes *who* is speaking. It cannot make sound. | No (frozen) |

All parts are **causal** (use only the past), so a live, streaming system is possible in principle.

### Side-blind vs side-aware NODE_V2

NODE_V2 comes in two versions:

- **Side-blind** (default): trained so it cannot tell left from right. During training, (1) the two talker streams
  are randomly swapped half the time, with the labels flipped to match, and (2) the EEG hemispheres are randomly
  mirrored half the time. It can say *when* attention moves, but not *to which side*.
- **Side-aware** (`--side aware`): no swapping or mirroring, plus an extra **ear head** that outputs
  P(attending right ear). It scores better (gate accuracy 66.9 % vs 54.7 %), but part of that gain may come from
  eye or motor signals. A mono mixture also has no sides, so "right ear" does not directly name a voice.

**Model 1 uses the side-aware version. Model 2 uses the side-blind version.**

---

## 3. Model 1: `eeg_diffusion` (the brain steers a diffusion model directly)

### The idea in one sentence

Feed the EEG signals straight into a diffusion transformer and let it **learn by itself** which voice in the
mixture to keep.

### Picture

```
EEG ──► NODE_V2 (frozen, side-aware) ──► e(t) + P(right ear) + P(switch) ──► Conditioner ──┐
                                                                                          │ "who to keep"
mixture ──► DAC encoder (frozen) ──► mixture latent ───────────────────────────┐           │
                                                                              ▼           ▼
                            pure random noise ──► uDiT denoiser × 20 steps ──► clean latent ──► DAC decoder ──► attended voice
```

It works on **4-second windows** (200 DAC frames).

### Step by step

**Step 1: Read the brain.** NODE_V2 gives, for every EEG frame (64 per second), 66 numbers:
e(t) (64) + ear logit (1) + hazard logit (1).

**Step 2: Read the mixture.** The DAC encoder turns 4 s of the mixture into 200 frames of 1024 numbers each.

**Step 3: The conditioner turns the brain signals into one token per audio frame.**
This is where "256 + 1 + 1" comes from:

| Ingredient | Starts as | What is done to it | Ends as |
|---|---|---|---|
| e(t) | 64 numbers at 64 Hz | learned **resampler** (causal convolutions, rate change 64 to 50 Hz, widened to 256) | **256** numbers at 50 Hz |
| ear | 1 number at 64 Hz | sigmoid gives P(right ear); for each audio frame take the latest finished EEG frame | **1** number at 50 Hz |
| hazard | 1 number at 64 Hz | sigmoid gives P(switch); same frame picking | **1** number at 50 Hz |

The three are joined side by side (**258** numbers), then a small learned network (258 to 256 to 256) mixes them
into **one 256-number condition token per audio frame**. The model also gets 1 s of earlier EEG as history.

```
e(t)    64 @ 64 Hz ──[learned resampler]──────► 256 @ 50 Hz ─┐
ear      1 @ 64 Hz ──[sigmoid + pick frame]───►   1 @ 50 Hz ─┼─► 258 ──[MLP]──► 256 @ 50 Hz ──► uDiT
hazard   1 @ 64 Hz ──[sigmoid + pick frame]───►   1 @ 50 Hz ─┘
```

**Step 4: Start from pure noise.** The target (the attended voice's DAC latent) is unknown, so the model starts
with random numbers.

**Step 5: Clean up the noise in 20 steps.** At each step the **uDiT** (a transformer: 8 blocks, width 256,
8 heads) receives:

- the current noisy guess, placed side by side with the mixture latent,
- the step number (how noisy the guess still is),
- the EEG condition tokens.

Each uDiT block does three things:

1. **Self-attention:** the audio frames look at each other across the 4 s.
2. **Cross-attention to the EEG tokens:** each audio frame looks at the brain information. *This is where the
   brain steers which voice to keep.* Audio frame *n* lines up with EEG token *n* on the same 50 Hz grid.
3. **A feed-forward layer** (MLP).

The step number scales and shifts the inside of each block (adaLN). The first 4 blocks pass shortcuts to the
last 4 blocks (long skip connections, as in a U-Net).

**Step 6: Decode.** The final latent goes through the DAC decoder and becomes the attended voice.

### Training

- Take the clean latent of the talker who was **actually attended** (from the 179/184 markers).
- Add a random amount of noise and train the uDiT to predict the "velocity" (a mix of the noise and the clean
  signal). The loss is mean squared error.
- Half of the training windows contain an attention switch, so the model must learn to change voice mid-window.
- Trained: resampler, conditioner MLP, uDiT. Frozen: NODE_V2, DAC.

### The comparison runs (`cond` setting)

| `cond` | What the model gets | Purpose |
|---|---|---|
| `none` | no EEG (one learned token repeated) | lower bound |
| `e` | e(t) | does the brain embedding help? |
| `e_ear` | e(t) + P(right ear) | does the ear help? |
| `e_ear_haz` | e(t) + P(right ear) + P(switch) | **proposed model** |
| `oracle` | voice embedding of the true attended talker | upper bound |

### Things to keep in mind

- **e(t) alone may not be enough.** In NODE_V2's own test, a model that let the mixture attend to e(t) scored
  50.6 % (chance level), the same as without EEG.
- **The ear signal may work through dataset shortcuts.** In `mix_001`–`030` the male is always on the left, in
  `031`–`060` the female is. The left talker is louder in 49 of 60 stimuli. If `e_ear` beats `e`, check with a
  shuffled-EEG control that the gain really comes from the brain.
- **Not fully streaming yet.** NODE_V2 and the resampler are causal, but the uDiT looks at the whole 4 s window.
- **Status (8 Dec 2026):** only the `overfit8` and `smoke` runs exist; the real ablations have not been trained.

---

## 4. Model 2: `switch_tse` (an explicit stay/switch loop)

### The idea in one sentence

Pick one voice, extract it, and keep asking the brain "are you still listening to this one?". If the answer is
clearly "no", swap to the other voice. If unsure, play the mixture.

### The helpers

| Helper | Real name | Job |
|---|---|---|
| **The Extractor** | flow-matching **generator** | given a voice photo, pulls that one voice out of the mixture |
| **The Photographer** | **ECAPA** | makes voice photos (192 numbers) |
| **The Brain Reader** | **NODE_V2** (side-blind) + its **matcher** | "which voice does the brain follow?" (from e(t)) and "did attention just jump?" (h(t)) |
| **The Decider** | **stay/switch filter** | keeps one number, P(listener moved to the other voice), and decides when to swap |

The generator and ECAPA are **different models**: ECAPA only *describes* a voice; the generator *produces* the
voice. The generator **never sees the EEG**. The EEG only decides which voice photo the generator gets.

### Picture

```
          ┌──────────────────────── feedback (its own past output) ───────────────────┐
          ▼                                                                           │
 ECAPA ─► a = photo of "my voice", b = photo of "the other voice"                     │
          │                                                                           │
 NODE_V2 matcher ─► margin m: brain follows my voice (+) or the other one (−)?        │
          │                                                                           │
 Stay/switch filter ◄── hazard h(t) ─► P(other)                                       │
          │                                                                           │
 Talker memory (the voice photo): keep, or swap to b                                  │
          │                                                                           │
 Generator (flow matching on DAC latents) ─► extracted voice ─► confidence gate ─► output
          └───────────────────────────────────────────────────────────────────────────┘
```

### Step by step at inference

**Before the loop (once per trial):**

1. NODE_V2 reads the whole trial's EEG and gives e(t) and h(t). It is causal, so this equals running it live.
2. For the first **4 s** the listener hears the plain mixture (warm-up; not scored).
3. **First voice photo:** ECAPA photographs the **mixture** at 1–4 s. The photo usually looks more like one of the
   two voices. Which one is close to a coin flip; the loop must correct it if it is wrong.
4. The Decider starts at "don't know": P(other) = 0.5.

**The loop, once per second** (example: the block that produces 10–11 s):

| Step | Who | What happens |
|---|---|---|
| 1. Extract | Generator | Takes the mixture from 7–11 s and the current voice photo; keeps only the newest second (10–11 s) of its output, with a 50 ms cross-fade. |
| 2. Split | — | output = "my voice" (e.g. Anna); mixture − output = "the other voice" (Ben). |
| 3. Photograph | ECAPA | Photos of the last 3 s: **a** = my voice, **b** = the other voice. |
| 4. Ask the brain (4 times, every 0.25 s) | NODE_V2 matcher | Compares e(t) with the speech of both parts over the last 2 s and gives the margin **m**: positive = brain follows my voice, negative = it follows the other voice. |
| 5. Decide (4 times) | Filter | Updates P(other) from three clues: time since the last switch (people stay ~10 s on average), the hazard h(t), and the margin m. |
| 6. Act | Loop | **P(other) > θ** and long enough since the last switch: **swap the photo to b**, flip P(other) to 1 − P(other), pause photo updates for 2 s. **Otherwise:** update the photo gently: 70 % old + 30 % a. |
| 7. Set the volume of the extracted voice | Gate | w = max(0, 1 − 2·P(other))^γ. Heard output = (1 − w) × mixture + w × extracted voice. |

The new photo is used from the **next** second on.

**Why "unsure → play the mixture":** playing the wrong voice is worse than playing both. With the mixture the
listener can still hear the person they want.

**Why steps 2–4 always use the pure extracted voice, not the gated output:** if they used the gated output, an
unsure moment would make the output equal to the mixture, the "other voice" would be silent, and the loop would
have nothing to compare.

**Timing:** about 1 s delay (the audio for 10–11 s is produced at 11 s). A switch is detected a few seconds after
it happens at best.

### Worked example

| Time | Listener | System |
|---|---|---|
| 0–4 s | listens to Anna | plays the mixture (warm-up) |
| 4 s | listens to Anna | first photo happens to look like Anna, so it extracts Anna |
| 5–19 s | listens to Anna | brain matches Anna, no jump: keeps Anna, plays her clearly |
| 20 s | **switches to Ben** | hazard rises ("attention jumped") |
| 21–23 s | listens to Ben | margin turns negative; P(other) climbs toward 0.5, so the output fades toward the mixture |
| ~24 s | listens to Ben | P(other) passes θ: **swap the photo to Ben** |
| 25 s on | listens to Ben | extracts Ben |

### Inside the generator

The generator is a **transformer** (8 blocks, width 512, 8 heads) that works on DAC latents with **flow matching**.

1. **Start point:** the **mixture** latent plus a little noise (not pure noise). The answer is already inside the
   mixture; the model only has to remove the other voice.
2. **8 small steps:** at each step the network looks at the current guess, the mixture, the step number and the
   voice photo, and outputs a direction ("change each frame this much to get closer to the target voice").
   The model takes 1/8 of that step.
3. **Decode** with the DAC decoder.

Inside the network:

- **Input:** current guess (1024) and mixture (1024) side by side, shrunk to 512 per frame, plus a time-position
  pattern.
- **8 blocks**, each: **self-attention** (frames look at each other to follow one voice through the 4 s), then an
  **MLP** (each frame processes what it gathered).
- **Control signal ("knobs", adaLN):** step number + voice photo, combined into one 512-number vector that scales
  and shifts every block. This is how the photo steers the network. It is **one photo for the whole 4 s**.
- **Output:** back to 1024 numbers per frame: the direction to move.

**Guidance w.** During training the photo is dropped 15 % of the time and the target is then the mixture, so the
model can make two predictions: "with photo" (toward the voice) and "without photo" (toward the mixture).
Direction = without + w × (with − without).

| w | Result | Correct talker | SI-SDRi |
|---|---|---|---|
| 0 | the mixture | 49.8 % | −2.26 dB |
| 0.5 | halfway | 80.4 % | −0.59 dB |
| **1** | **the target voice** | **99.6 %** | **−0.51 dB** |
| 1.5 | over-pushed, distorted | 99.6 % | −4.45 dB |

In the closed loop the generator runs at w = 1. The "unsure → mixture" blend is done outside, with the **real**
mixture, because the generator's own w = 0 output is 2.3 dB worse than the real mixture.

### Training (three stages)

1. **Stage B, generator (no EEG).** Random 4 s pieces, random target talker. The photo is that talker's ECAPA
   embedding from **another part** of the same stimulus, deliberately spoiled with up to 30 % of the other
   talker's photo plus a little noise (to mimic the imperfect self-made photos at test time). Random loudness
   ±6 dB. 15 % of the time: no photo, target = the mixture.
2. **Switch filter.** Fitted with the true switch times on the **validation listens only**, which NODE_V2 never
   saw, so the filter does not over-trust a margin the encoder has memorised (the mistake SGAD made).
3. **Stage C, joint fine-tune** at a low learning rate (planned).

### Results so far (test set, 144 listens)

| Test | Result | Meaning |
|---|---|---|
| Generator with the **correct** photo | 99.6 % correct talker, −0.51 dB SI-SDRi | picks the right voice; sound quality still low |
| Switching with a **perfect** extractor (clean talkers) | 51.6 % memory accuracy, +0.23 dB gated | the hazard helps a little; the margin is too weak |
| **Full loop, hard** (w = 1) | 49.1 % correct, −7.81 dB | at chance: 0.3 swaps per trial vs 5.1 true switches |
| **Full loop, gated** | −0.22 dB | the gate protected the listener (mean w = 0.15) |
| Full loop with the **true** photo (upper bound) | 96.4 % correct, −0.95 dB | even perfect switching is limited by the generator |

The filter learned to trust the **hazard** (weight 1.78) and to almost ignore the **margin** (weight shrank from
2.4 to 0.45).

**Main limits:** (1) the brain matcher ("which voice?") is too weak, about 55 % on 2 s windows; with a stronger
matcher (FCTNet from SGAD) the same filter reached 61.8 % and +1.27 dB. (2) The generator's sound quality.

---

## 5. The two models side by side

| | Model 1: `eeg_diffusion` | Model 2: `switch_tse` |
|---|---|---|
| Main idea | EEG steers the generator directly | an explicit loop decides whose voice to extract |
| Who decides "which voice" | the model itself, implicitly | the stay/switch filter, explicitly |
| NODE_V2 version | **side-aware** (`convside_s0_fs`) | **side-blind** (`conv_s0_fs`) |
| EEG signals used | e(t), ear, hazard | e(t) (through the matcher margin), hazard |
| Does the generator see EEG? | **yes**, cross-attention to EEG tokens | **no**, only a voice photo |
| How the condition enters | cross-attention, one token per frame | adaLN "knobs", one photo per 4 s window |
| Generator | uDiT, diffusion (v-prediction) | transformer, flow matching |
| Starts from | pure noise | mixture + a little noise |
| Steps at inference | 20 (DDIM) | 8 (Euler) |
| Width / blocks | 256 / 8 (with long skips) | 512 / 8 |
| Audio space | DAC latents | DAC latents |
| Uses ECAPA | only for the `oracle` upper bound | yes, for the voice photos |
| Fallback when unsure | none built in | plays the real mixture |
| Clean speech at test time | none | none |
| Streaming | causal EEG side; uDiT sees the whole 4 s window | 1 s blocks, ~1 s delay |
| Status | ablations not trained yet | end-to-end results available |

---

## 6. Common questions

**Does either model need clean speech of the talkers at test time?**
No. Clean speech is used only in training (as targets, and for the photos in `switch_tse` Stage B) and in
diagnostic upper bounds. `switch_tse` starts from a photo of the mixture itself. (The older `flowtse` and
`diffusion` folders do need a clean 4 s enrollment clip.)

**NODE_V2 was trained with clean speech of both talkers. How can it help with a mixture?**
Clean speech is only the *teacher* that shapes e(t). The encoder itself reads only EEG. At test time something
else must link e(t) to one voice in the mixture: in `switch_tse` the loop makes its own two streams (output and
remainder) and compares e(t) with each; in `eeg_diffusion` the diffusion model must learn that link.

**Is the generator the same as ECAPA?**
No. ECAPA turns a voice into 192 numbers (a description). The generator turns mixture + description into audio.

**Would a 256-d e(t) help?**
Probably not. The conditioner already widens e(t) to 256; NODE_V2's whole internal width is 64, and e(t) is
nowhere near saturated (~55 % matching). It would also need NODE_V2 retraining and a 4× larger cache.
More promising: give the ear and hazard signals a stronger role (embed them, or let the hazard scale the
cross-attention the way NODE_V2's fusion probe does).

**Can DAC be replaced by wav2vec 2.0?**
wav2vec has **no decoder** and drops much of the speaker identity, so a vocoder would have to be trained and might
blur the voice. Better: use wav2vec features as an **extra input** and keep DAC as the output space (both run at
50 frames per second).

**Other encoder + decoder options:**

| Option | Why consider it |
|---|---|
| Mel + Vocos (already in `flowtse`) | simple, smooth, already installed |
| STFT (already in `diffusion`) | exact reconstruction, no codec ceiling (DAC caps SI-SDR at ~8–9 dB) |
| EnCodec (installed) | close relative of DAC, 24 kHz, 75 Hz |
| SpeechTokenizer, X-Codec 2 | wav2vec/HuBERT-like meaning **with** a decoder, 16 kHz, 50 Hz |
| FACodec | splits content, prosody and **voice identity** into separate parts |
| Mimi | very low frame rate (12.5 Hz), built for streaming |

Before switching codecs: check disk space, install with `--no-deps` if needed, and measure encode-decode SI-SDR on
the test stimuli first.

---

## 7. Where the code lives

| Path | What |
|---|---|
| `src/NODE_V2/` | EEG encoder (`model.py`, `train.py`, `data.py`: swap and mirror augmentation in `CropDataset`) |
| `src/eeg_diffusion/resample.py` | causal 64 to 50 Hz resampler |
| `src/eeg_diffusion/solospeech/` | Model 1: `conditioning.py`, `udit.py`, `diffusion.py`, `model.py`, `train.py`, `config.yaml`, `run_all.sh` |
| `src/eeg_diffusion/docs/encoders.pdf` | NODE_V2 and DAC write-up, figures |
| `src/switch_tse/` | Model 2: `model.py` (generator, DAC), `data.py` (ECAPA, training crops), `switch.py` (filter), `evaluate.py` (closed loop: `run_loop`), `config.py` |
| `Docs/TSE_switching_module.docx` | Model 2 design document and results |

## 8. Next steps noted so far

- Model 1: train the `cond` ablations (`none`, `e`, `e_ear`, `e_ear_haz`, `oracle`) and add a shuffled-EEG check.
- Model 2: improve the NODE_V2 matcher (the main limit), train the generator longer, try more sampling steps.
- Both: free disk space first (1.7 GB free on 8 Dec 2026).
