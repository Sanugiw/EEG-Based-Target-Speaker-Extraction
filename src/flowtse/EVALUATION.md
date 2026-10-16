# Evaluation: short windows that follow the subject's attention

The target of every window is the talker **the subject actually attended**: the true 179 / 184
attention markers of each listen (subject × EEG trial), turned into segments as `../saasdnet` does.
The metrics are those of `../diffusion`, extended because FlowTSE outputs a mel. `../diffusion`
(DiffSpEx) uses an artificial L, R, L, R target schedule instead, so its numbers are **not directly
comparable**.

## Protocol (`evaluate.py`)

1. Every **listen** of a test stimulus is evaluated: 18 subjects × 8 test stimuli = 144 listens.
2. The listen's mixture `left + right` is covered by **2 s windows starting at the subject's first
   attention marker** (the lead-in before it has no label), **one every 1 s** (`--hop_s`, default half
   the window): 8,030 windows on the test split.
3. Each window's **target** is the talker the subject attended in it (the majority of the true labels
   inside the window). The window's mixture and a **4 s clean enrollment** of that talker from outside
   the window go through the ODE. Nothing else tells the model which talker to keep.
4. Every listen is rebuilt by a **label-aware overlap-add**: each output sample is the (Hann-weighted)
   mean over the windows whose target is the talker the subject attended **at that sample**. Samples
   before a switch come from windows of the old talker, samples after it from windows of the new one,
   so the output switches where the subject did. A sample no such window covers falls back to all
   covering windows and counts as missed (`coverage`).
5. The rebuilt listen is scored **per true attention segment** (switch to switch, at least
   `MIN_SEG_S` = 1 s; 902 segments on the test split) and as a whole, always against the **exactly
   attended talker** (`wav/<listen>_{extracted,attended,mixture}.wav`, 24 kHz).

Why the overlap: a non-overlapping 2 s window can follow only one talker, so where the subject switches
inside it, the output stays on the wrong talker until the next window (4.3 % of the attended time).

| hop | windows (test) | attended time from a window of the attended talker | segments ≥ 1 s fully covered |
|---|---|---|---|
| 2 s (no overlap, for reference) | 4,050 | 95.7 % | 24 % |
| **1 s** (default) | 8,030 | **99.9 %** | **94 %** |
| 0.5 s | 15,990 | 99.9 % | 95 % |
| 0.25 s | 31,902 | 99.9 % | 95 % |

The remaining 0.1 % are segments shorter than about 1 s, which no 2 s window can have as its majority.

Metrics are computed at **8 kHz** (`METRIC_SR`, as DiffSpEx), after resampling the 24 kHz output and
references with the same filter. `--metric_sr 16000` uses 16 kHz and wide-band PESQ.

## Why waveform SI-SDR is not enough here

With the **pretrained Vocos** the phase is invented, so the output is not sample-aligned with the
reference. Copy-synthesis of the **clean** target mel already gives about −20 dB SI-SDR. Its SI-SDR
against the target and against the interferer are then both meaningless, and so is a waveform
"correct talker" test built on them. Two remedies are provided:

* a **phase-blind** test on STFT magnitudes (always computed). On the same clean copy-synthesis it
  gives +12 dB and 100 % correct talker. The unprocessed mixture gives +2.4 dB.
* the **phase-conditioned vocoder** (`--vocoder phase`), whose waveform SI-SDR is meaningful.

## Metrics (per attention segment, `segments.csv`)

| column | meaning |
|---|---|
| `mag_si_sdr` | SI-SDR between \|STFT(estimate)\| and \|STFT(target)\| (32 ms Hann, 8 ms hop, no mean removal), dB |
| `mag_si_sdr_itf` | the same against the interferer |
| `mag_si_sdr_mix`, `mag_si_sdr_i` | the mixture's value, and the improvement over it |
| **`correct`** | **1 if `mag_si_sdr > mag_si_sdr_itf`**: the output is closer to the attended talker. Its mean is the **accuracy** |
| `margin` | `mag_si_sdr − mag_si_sdr_itf` |
| `mix_correct` | the same test on the unprocessed mixture: the **loudness baseline** |
| `si_sdr`, `si_sdr_itf`, `si_sdr_i` | waveform SI-SDR against the target / interferer, improvement over the mixture (meaningful with `--vocoder phase` only) |
| `correct_wav` | the waveform test, `si_sdr > si_sdr_itf` (the accuracy to report with `--vocoder phase`) |
| `subject`, `eeg_trial`, `seg_idx`, `t0_s`, `dur_s` | the listen, and where the segment lies in its rebuilt stream |
| `coverage` | fraction of the segment taken from windows of the attended talker (1 = no missed sample) |
| `spk_sim`, `spk_sim_itf` | ECAPA cosine of the output with the target's / interferer's 60 s embedding (paper: SIM) |
| `correct_spk` | `spk_sim > spk_sim_itf`: does the output **sound like** the target talker? |
| `pesq`, `stoi`, `estoi` | PESQ (NB at 8 kHz, WB at 16 kHz), STOI, ESTOI (paper) against the target |
| `lr_cosine` | talker similarity of the stimulus (ECAPA cosine of the left and right talker) |
| `valid` | 0 if the segment is shorter than `MIN_SEG_S` or its target about silent (RMS < 1e-3); excluded from summaries |

`summary.json` aggregates these overall, by side, by target gender, by talker similarity, by subject and
by segment length (`by_duration`), and for the rebuilt listens (`streams`); `coverage` and `short` (the
segments under `MIN_SEG_S`) describe the overlap-add.

## The paper's metrics (Table 1: PESQ, ESTOI, OVRL, DNSMOS, SIM)

Computed at **16 kHz** (the 24 kHz output and the references are resampled), for the output, the
mixture and the clean target, i.e. the paper's "FlowTSE", "Mixture" and "Clean" rows.
`--no_paper` skips them.

| column | meaning |
|---|---|
| `pesq16`, `mix_pesq16` | wide-band PESQ of the output / the mixture against the target |
| `estoi16`, `mix_estoi16` | ESTOI of the output / the mixture against the target |
| `ovrl`, `sig`, `bak` | DNSMOS P.835 overall / signal / background of the output (paper: **OVRL**) |
| `dnsmos` | DNSMOS P.808 MOS of the output (paper: **DNSMOS**) |
| `mix_ovrl`, `mix_dnsmos`, `ref_ovrl`, `ref_dnsmos` | the same for the mixture and the clean target |
| `spk_sim`, `mix_spk_sim` | ECAPA cosine of the output / the mixture with the target talker (paper: **SIM**) |

`summary.json` → `paper_table` (means over attention segments) and `paper_table_streams` (the whole rebuilt
listens, each scored as one utterance), printed by `evaluate.py` as a Table-1-style block, and plotted
in `figs/paper_metrics.png`.

DNSMOS (`metrics.DNSMOS`) is Microsoft's reference `dnsmos_local.py`, ported and batched; it reproduces
the reference scores to 4 decimals. Two details matter when reading it:

* **Short clips.** DNSMOS scores 9.01 s segments, and shorter clips are tiled until long enough
  (as in the reference script). Tiled short clips score lower than natural speech: the same clean
  talker gets OVRL 2.6 on 2 s windows and 3.0 on its 60 s recording. Compare FlowTSE with the
  Clean and Mixture rows computed **the same way**, not with the paper's absolute numbers;
  `paper_table_streams` (about 56 s per listen, no tiling) is the closer match to the paper's setting.
* **Level.** DNSMOS depends on the level, and the phase vocoder's level is arbitrary (SI-SDR
  loss), so each output segment is scaled to its target's RMS first.

PESQ is level-aligned and ESTOI is scale-invariant, so neither needs that. The mixture and clean
scores do not depend on the model and are cached in `cache/flowtse/paper_refs_segments_<hash>.npz`.

**How to judge the accuracy.** Compare it with **50 %** (no conditioning effect) and with `mix_acc`
(the loudness baseline). The three tests should agree on a working model. If `acc_spk` is high but
`acc` is low, the output has the right voice but the wrong content.

## Figures (`plots.py --eval <tag>`)

`sisdr_hist.png`, `accuracy_by_group.png` (also with the speaker-embedding accuracy),
`paper_metrics.png`, `target_vs_interferer.png`, `accuracy_by_subject_and_duration.png`,
`stream_<listen>.png` (the true attention segments, a red strip where no window of the attended talker
covers the sample, the mixture, the attended reference and the output), `example_segments.png`. They
plot waveform SI-SDR for `--vocoder phase` runs and magnitude SI-SDR for `vocos` runs. The kept
per-window runs get the per-window versions of these figures.

`plots.py --compare <tag> ...` puts several FlowTSE evaluations side by side.

`plots.py --flow --reverse` → `flow_reverse.png`: the ODE from the **same** mixture and noise under
the LEFT and the RIGHT enrollment.

## Expectations and caveats

* The cue is a clean enrollment of the attended talker, chosen from the **true** labels: this measures
  extraction given perfect knowledge of the attention, the upper bound for an EEG-driven system.
* Attention segments shorter than about 1 s cannot be followed by 2 s windows (their samples fall back
  to the covering windows); they are not scored (`short` in `summary.json`).
* The phase vocoder's waveform SI-SDR is bounded by how well it does from **clean** mels (logged by
  `train.py --vocoder`). FlowTSE's generated mels are imperfect, so expect less than that bound.
* Every subject listened to the same 8 test stimuli; the subjects differ only in when they switched,
  so the 144 test listens share their audio.
