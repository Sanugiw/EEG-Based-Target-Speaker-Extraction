"""Check recording, stimulus, and normalization isolation for the AASD trial folds."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
from scipy.io import loadmat

from src.Encoder_NODE.config import CACHE_DIR, EEG_DIR, MIRROR_PERM
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import WINDOW, windows_for_listen


def source_clips(stimulus_list):
    workbook = openpyxl.load_workbook(stimulus_list, read_only=True, data_only=True)
    rows = iter(workbook.active.values)
    headers = [str(header).strip() for header in next(rows)]
    clips = {row["TrialID"]: tuple(row[column] for column in ("MaleFile", "FemaleFile") if row[column])
             for values in rows if (row := dict(zip(headers, values)))["TrialID"] is not None}
    workbook.close()
    return clips


def recording_stats(recordings):
    by_subject = defaultdict(list)
    for row in recordings.values():
        by_subject[row["subject"]].append(row)
    rms, hashes, metadata = {}, defaultdict(list), {}
    for subject, rows in by_subject.items():
        release = loadmat(EEG_DIR / subject / f"{subject}.mat", squeeze_me=True, struct_as_record=False)["EEG_new"]
        if subject == "S1":
            metadata = {field: str(getattr(release, field, None))[:3000]
                        for field in ("history", "srate", "xmin", "xmax", "trials")}
        for row in rows:
            key = row["subject"], row["trial"]
            eeg = release.data[:, :, row["trial"]]
            hashes[hashlib.sha256(np.ascontiguousarray(eeg).tobytes()).hexdigest()].append(key)
            powers = []
            for offset, _, _ in windows_for_listen(row):
                samples = eeg[:, offset:offset + WINDOW].astype(np.float32)
                samples -= samples.mean(-1, keepdims=True)
                stored = np.ascontiguousarray(samples.astype(np.float16)).astype(np.float32)
                powers.append(np.sqrt(np.mean(stored**2, axis=-1)))
            rms[key] = np.asarray(powers).reshape(-1, eeg.shape[0])
        print(f"{subject}: checked {len(rows)} recordings", flush=True)
    return rms, [keys for keys in hashes.values() if len(keys) > 1], metadata


def audit(run, records, rms, clips, *, by_mixture):
    folds = json.loads((run / "manifest.json").read_text())["folds"]
    output, seen = [], set()
    for i, fold in enumerate(folds, 1):
        if by_mixture:
            parts = {split: {key for key, row in records.items() if row["mix_file"] in mixtures}
                     for split, mixtures in fold.items()}
        else:
            parts = {split: set(map(tuple, keys)) for split, keys in fold.items()}
        train, val, test = (parts[split] for split in ("train", "val", "test"))
        if train & val or train & test or val & test or seen & test or train | val | test != set(records):
            raise ValueError(f"{run.name} fold {i} has invalid recording membership")
        seen |= test
        per_channel = np.median(np.concatenate([rms[key] for key in sorted(train)]), axis=0)
        scale = np.maximum((per_channel + per_channel[MIRROR_PERM]) / 2, 1e-6)
        saved = np.load(run / f"fold_{i:02d}" / "channel_scales.npy")
        # The independent reconstruction may sum float32 samples in a different order.
        np.testing.assert_allclose(scale, saved, rtol=1e-6, atol=1e-6)
        train_mix, val_mix, test_mix = ({records[key]["mix_file"] for key in parts[split]}
                                        for split in ("train", "val", "test"))
        train_subject_mix = {(key[0], records[key]["mix_file"]) for key in train}
        train_utterances = {wav for key in train for wav in clips[records[key]["trial_id"]]}
        output.append(dict(fold=i, training_trials=len(train), validation_trials=len(val), test_trials=len(test),
                           train_val_mixture_overlap=len(train_mix & val_mix),
                           train_test_mixture_overlap=len(train_mix & test_mix),
                           val_test_mixture_overlap=len(val_mix & test_mix),
                           test_trials_reusing_train_mixture=sum(records[key]["mix_file"] in train_mix for key in test),
                           test_trials_reusing_train_mixture_within_subject=sum(
                               (key[0], records[key]["mix_file"]) in train_subject_mix for key in test),
                           test_trials_reusing_named_source_clip=sum(
                               any(wav in train_utterances for wav in clips[records[key]["trial_id"]]) for key in test),
                           max_training_only_scale_difference=float(np.abs(saved - scale).max())))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--grouped", type=Path, required=True)
    parser.add_argument("--stimlist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    listens = json.loads((CACHE_DIR / "listens.json").read_text())
    recordings = {(row["subject"], row["trial"]): row for row in listens}
    clips = source_clips(args.stimlist)
    rms, duplicates, metadata = recording_stats(recordings)
    result = dict(recordings=len(recordings), identical_released_eeg=duplicates, released_sample_metadata_S1=metadata,
                  trial=audit(args.trial, recordings, rms, clips, by_mixture=False),
                  grouped=audit(args.grouped, recordings, rms, clips, by_mixture=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(f"Audit saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
