"""Build the training cache from dataset/.

    python prepare_data.py              # all subjects
    python prepare_data.py S1 S2        # selected subjects
    python prepare_data.py --force      # rebuild subjects already cached

cache/neurocodec/
    audio/<stem>.npy       (3, N) float32 [mono mixture, left-ear talker, right-ear talker],
                           shared by all subjects
    eeg/<subj>_t<k>.npy    (62, 7680) float32, pre-processed
    eeg/<subj>_t<k>_spk.npy (7680,) int8 attended ear per EEG sample (0 left, 1 right, -1 unknown)
    index.json             one record per (subject, trial)

Trials are stored whole and windowed on the fly by data.py.
"""
import json
import sys

import numpy as np

import config as C
import dataset_io as D


def prepare_audio(row):
    stem = D.audio_path(row).stem
    out = C.AUDIO_CACHE / f"{stem}.npy"
    if not out.exists():
        lr = D.load_stereo(D.audio_path(row))
        np.save(out, np.concatenate([lr.mean(0, keepdims=True), lr]))
    return stem, int(np.load(out, mmap_mode="r").shape[1])


def prepare_subject(subj, stim):
    data, events = D.load_subject(subj)
    recs = []
    for k, (raw, ev) in enumerate(zip(data, events)):
        row = D.stim_row(ev, stim)
        stem, n_audio = prepare_audio(row)
        eeg = D.preprocess_eeg(raw)
        spk = D.speaker_timeline(ev, eeg.shape[1])
        name = f"{subj}_t{k:03d}"
        np.save(C.EEG_CACHE / f"{name}.npy", eeg)
        np.save(C.EEG_CACHE / f"{name}_spk.npy", spk)
        left, right = D.ear_genders(row)
        recs.append({
            "subject": subj, "subject_idx": C.SUBJECTS.index(subj), "trial": k,
            "trial_id": int(row["TrialID"]), "trigger": int(row["Trigger"]), "audio": stem,
            "ear_condition": str(row["EarCondition"]), "left": left, "right": right,
            "eeg": f"{name}.npy", "spk": f"{name}_spk.npy",
            "n_eeg": int(eeg.shape[1]), "n_audio": n_audio, "sr": C.CODEC_SR,
            "switch_times": [round(float(t), 3) for t in
                             (np.flatnonzero(np.diff(spk.astype(int)) != 0) + 1) / C.EEG_FS],
            "frac_right": round(float((spk == 1).mean()), 3),
            "frac_unknown": round(float((spk < 0).mean()), 3),
        })
    return recs


def main():
    subjects = [a for a in sys.argv[1:] if not a.startswith("--")] or C.SUBJECTS
    force = "--force" in sys.argv
    C.AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    C.EEG_CACHE.mkdir(parents=True, exist_ok=True)
    index = json.loads(C.INDEX_JSON.read_text()) if C.INDEX_JSON.exists() else []
    stim = D.load_stimlist()

    for s in subjects:
        if any(r["subject"] == s for r in index) and not force:
            print(f"[{s}] already cached - use --force to rebuild")
            continue
        recs = prepare_subject(s, stim)
        index = [r for r in index if r["subject"] != s] + recs
        index.sort(key=lambda r: (r["subject_idx"], r["trial"]))
        C.INDEX_JSON.write_text(json.dumps(index, indent=1))
        print(f"[{s}] {len(recs)} trials, {len({r['trial_id'] for r in recs})} distinct stimuli, "
              f"{np.mean([len(r['switch_times']) for r in recs]):.1f} switches/trial, "
              f"{np.mean([r['frac_unknown'] for r in recs]) * 100:.1f}% unknown attention", flush=True)

    val, test = set(C.VAL_TRIALS), set(C.TEST_TRIALS)
    n_val = sum(r["trial_id"] in val for r in index)
    n_test = sum(r["trial_id"] in test for r in index)
    print(f"\n{C.INDEX_JSON}: {len(index)} trials from {len({r['subject'] for r in index})} subjects"
          f" | split train {len(index) - n_val - n_test} / val {n_val} / test {n_test} trials")


if __name__ == "__main__":
    main()
