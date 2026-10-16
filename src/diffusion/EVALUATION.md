# Evaluation: short windows with an alternating target

## Protocol (`evaluate.py`)

1. Each test stimulus (60 s) is cut into **consecutive, non-overlapping windows** (default 2 s, so
   30 per stimulus and 240 on the test split).
2. Each window gets a **target side** from the schedule:

   | `--schedule` | target of window w |
   |---|---|
   | `alternate` (default) | L, R, L, R, … (`--first 1` starts with R) |
   | `left` / `right` | always that side |
   | `random` | random side per window (seeded) |
   | `eeg` | the ear the subject attended in that window (majority of the 179/184 timeline; windows with < 80 % known labels are skipped) |

3. The window's mixture `left + right` and an ECAPA embedding of the **target** talker (clean audio
   from outside the window) go through the reverse SDE. Nothing else tells the model which talker to keep.
4. The windows of each stimulus are **stitched back** into a 60 s stream whose target switches
   every window. These are saved as `wav/<stream>_{extracted,reference,mixture}.wav`.

The same mixture is used for both targets across a run. If the model ignored the embedding, it
would output the same talker in every window and score about 50 % accuracy, with one side near
100 % and the other near 0 %.

## Metrics (per window, `windows.csv`)

| column | meaning |
|---|---|
| `si_sdr` | SI-SDR(estimate, target) in dB, the paper's main metric |
| `si_sdr_itf` | SI-SDR(estimate, interferer) |
| `si_sdr_mix` | SI-SDR(mixture, target): the starting point |
| `si_sdr_i` | `si_sdr − si_sdr_mix`: improvement (paper's SI-SDRi) |
| **`correct`** | **1 if `si_sdr > si_sdr_itf`**: the output is closer to the requested talker. Its mean is the **accuracy** |
| `margin` | `si_sdr − si_sdr_itf` in dB: how decisively the right talker was picked |
| `mix_correct` | the same test applied to the unprocessed mixture: the **loudness baseline** (whichever talker is louder "wins") |
| `pesq`, `stoi` | narrow-band PESQ and STOI against the target (`--no_quality` skips them) |
| `lr_cosine` | ECAPA cosine between the two talkers of the stimulus (how similar they sound) |
| `emb_cos_target`, `emb_cos_interf` | cosine of the conditioning embedding with each talker's 60 s embedding |
| `valid` | 0 if the target is about silent in the window (RMS < 1e-3). Such windows are excluded from summaries |

`summary.json` aggregates all of these overall, by side, by target gender, by talker similarity,
by subject (eeg), and for whole stitched streams.

**How to judge the accuracy.** Compare it with **50 %** (no conditioning effect) and with `mix_acc`
(the loudness baseline). Because the left-ear channel is usually louder (49 of 60 stimuli, mainly because the
right-ear female talkers of `mix_001`–`mix_030` are ~7 dB quieter), the **target-right** accuracy
is the honest test of extraction.

## Figures (`plots.py --eval <tag>` → `results/diffusion/<tag>/figs/`)

| file | what to look for |
|---|---|
| `sisdr_hist.png` | SI-SDR distribution, split by talker similarity (paper Fig. 3) and by target side. A **bimodal** shape means the model either extracts well or extracts the wrong talker; the lower mode should shrink as training improves |
| `accuracy_by_group.png` | accuracy (with the mixture baseline) and SI-SDRi, for all / left / right / female / male targets |
| `target_vs_interferer.png` | each window as a point: above the diagonal = right talker. Points far above the diagonal are confident correct extractions |
| `accuracy_vs_position_and_embedding.png` | accuracy along the stimulus, and whether a more distinctive enrollment embedding gives a larger margin |
| `stream_<name>.png` | first 20 s of a stitched stream: L/R schedule band, mixture, scheduled reference, output, and per-window SI-SDR tags (green = correct talker, red = wrong) |
| `example_windows.png` | best / median / worst window: mixture, ground truth, prediction (paper Fig. 4) |

Across runs, `plots.py --compare tagA tagB …` → `results/diffusion/figs/compare.png` plots
accuracy (all / left / right / baseline), SI-SDR, SI-SDRi, stitched-stream SI-SDR, PESQ and STOI
side by side. Use it for the **window-length sweep** (0.5 / 1 / 2 / 4 s) or `chunk` vs `mean` enrollment.

`visualize_sde.py --reverse` → `sde_reverse.png` shows the reverse trajectory from the **same**
mixture under the LEFT and the RIGHT embedding. This is the clearest picture of the conditioning
at work.

## Expectations and caveats

* The paper reports 12.9 dB SI-SDR and 10.3 dB SI-SDRi on WSJ0-2mix after 250 GPU-hours on 30 h of
  audio. Here the training set is 46 min, so expect lower numbers.
* Shorter windows give the model less context to separate the voices, and give more boundary
  artifacts in stitched streams. The sweep shows how quickly accuracy degrades.
* Every stitched-stream SI-SDR includes window-boundary discontinuities. Per-window metrics are the
  primary numbers.
* `--schedule eeg` uses the **true** attention labels. It is an upper bound for an EEG-driven
  system, where a decoder would have to predict the side.
