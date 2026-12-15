# EEG-conditioned SoloSpeech: presentation

Slide content for the 4-slide deck. Details are in `report.pdf` and `architecture.pdf` in this folder.
Online deck: https://claude.ai/artifact/4rEBuwR2b1ocgeUYj3eUxd

---

## 1. Architecture: SoloSpeech with an EEG cue

Cue path replaced; codec swapped for frozen DAC; extractor shrunk to 13.8 M.

**SoloSpeech (paper)**
- Mixture: T-F VAE encoder → uDiT (12 L, 768-d, 200.8 M) → VAE decoder → corrector
- Cue: clean cue utterance → T-F VAE encoder → condition transformer (12 L, 384-d) → cross-attention

**Ours**
- Mixture: DAC encoder (frozen) → LatentNorm → uDiT (8 L, 256-d, 13.8 M) → 12 RVQ + DAC decoder (corrector not used)
- EEG (62 ch): NODE_V2 (frozen, 139 k) → causal resampler 64 → 50 Hz → MLP (+ ear, hazard) → cross-attention

Replaced: DAC, NODE_V2, MLP. New: LatentNorm, resampler. Removed: corrector.

## 2. Implementation

**Audio**
- Frozen pretrained DAC (16 kHz, 50 Hz latents)
- Decode with 12 RVQ codebooks (9.5 dB ceiling)
- Per-channel LatentNorm

**EEG condition**
- Frozen NODE_V2: embedding, ear and hazard
- Causal resampler 64 → 50 Hz, then MLP
- 200 frames per window plus 1 s EEG history

**Diffusion and training**
- uDiT 8 layers, 256-d, 13.8 M; v-prediction; DDIM 20 steps
- 4 s windows, half with a switch; sample-exact target switching
- AdamW 1e-4, EMA, bf16, ±6 dB gain, early stopping

## 3. Results

4 s windows. Mixture alone ≈ +0.64 dB SI-SDR.

| Run | Condition | SI-SDR | SI-SDRi | Correct talker (val) | Correct talker (train) |
|---|---|---|---|---|---|
| proposed | e + ear + hazard | −3.08 dB | −3.72 dB | 72.9% | 91.4% |
| eeg_e_ear | e + ear | −3.30 dB | −3.94 dB | 70.8% | 90.6% |
| eeg_e | e only | −3.53 dB | −4.17 dB | 70.8% | 91.8% |
| noeeg | none | −5.38 dB | −6.02 dB | 52.1% | 49.2% |

SI-SDR columns: 96 validation windows. Train column: 256 train windows. Test set not yet evaluated.

## 4. Takeaways

Latency: 829 ms per 4 s window at 20 DDIM steps (RTF 0.21), about 4.8 s end to end.

**Works**
- EEG gives 71–73% correct talker vs 52% without
- Selection holds through attention switches
- Training pipeline and checks verified

**Limits**
- EEG cue overfits: 91% train vs 71% validation
- Generator underfits: about 0 dB on train, ceiling 9.5 dB
- Corrector not used

**Next**
- SoloSpeech corrector with masked reference
- Larger uDiT or condition transformer
- Stronger EEG regularisation
- Test-set evaluation with bootstrap CIs
