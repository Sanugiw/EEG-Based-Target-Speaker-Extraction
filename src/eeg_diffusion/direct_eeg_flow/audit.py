"""Data and front-end audit (no training). Run from the project root, ~1 min:

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.audit

split sizes and stimulus disjointness, duplicated audio across IDs, channel identity (mixture = L + R, L/R are
single talkers), clipping and gain, markers 179/184, NODE_V2 feature scale (logits vs probabilities), pair coverage,
and the provenance of the frozen EEG encoder and conditioner (contamination disclosure).
"""
import hashlib
import json
from collections import defaultdict

import numpy as np

from ..solospeech.frozen import ROOT, load_cfg
from .data import TrainPairs, load_data


def main():
    cfg = load_cfg(ROOT / "src/eeg_diffusion/direct_eeg_flow/config.yaml")
    base = load_cfg(ROOT / cfg["paths"]["base_config"])
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    rep = {}
    sp = {s: data.split(s) for s in ("train", "val", "test")}
    rep["listens"] = {s: len(v) for s, v in sp.items()}
    stim = {s: {l["mix_file"] for l in v} for s, v in sp.items()}
    rep["stimuli"] = {s: len(v) for s, v in stim.items()}
    rep["stimulus_overlap"] = {f"{a}-{b}": len(stim[a] & stim[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    rep["trial_ids"] = {s: sorted({l["trial_id"] for l in v}) for s, v in sp.items() if s != "train"}
    h = defaultdict(list)
    for m, x in data.audio.items():
        h[hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()].append(m)
    rep["duplicate_audio_groups"] = [v for v in h.values() if len(v) > 1]
    corr, peak, lr_db = [], [], []
    for m, x in data.audio.items():
        corr.append(float(np.corrcoef(x[0], x[1])[0, 1]))
        peak.append(float(np.abs(x).max()))
        lr_db.append(float(10 * np.log10(np.mean(x[0] ** 2) / np.mean(x[1] ** 2))))
    rep["channels"] = dict(max_abs_LR_correlation=float(np.max(np.abs(corr))), max_peak=float(np.max(peak)),
                           max_peak_of_mono_sum=float(max(np.abs(x[0] + x[1]).max() for x in data.audio.values())),
                           left_minus_right_db_mean=float(np.mean(lr_db)),
                           note="L and R uncorrelated -> each channel is one talker (not a binaural mix of both)")
    first = [int(l["labels"][l["labels"] >= 0][0]) for l in data.listens]
    rep["markers"] = dict(code_map={"179": "left (0)", "184": "right (1)"},
                          first_state_left_frac=float(np.mean(np.array(first) == 0)),
                          lead_in_unlabelled_s_mean=float(np.mean([np.argmax(l["labels"] >= 0) / 128 for l in data.listens])))
    f = np.asarray(data.feats[:64], dtype=np.float32)
    rep["node_features"] = dict(ear_range=[float(f[..., 64].min()), float(f[..., 64].max())],
                                hazard_range=[float(f[..., 65].min()), float(f[..., 65].max())],
                                note="ranges outside [0, 1] -> cached values are logits; sigmoid applied once in FrontEnd")
    tp = TrainPairs(data, cfg)
    keys = [k for k, v in tp.by_key.items() if len(v) > 1]
    rng = np.random.default_rng(0)
    sample = [tp.items[bool(rng.random() < 0.5)][rng.integers(1000)] for _ in range(400)]
    rep["pairs"] = dict(window_keys_with_multiple_listeners=len(keys), keys_total=len(tp.by_key),
                        frac_draws_with_differing_partner=float(np.mean([tp.partner(li, s0) is not None for li, s0 in sample])))
    node_cfg = (ROOT / "src/NODE_V2/config.py").read_text()
    rep["contamination"] = dict(
        node_v2="trained on the same TrialID split (VAL 3,11,..,59 / TEST 7,15,..,61 held out from training); "
                "stage2_best.pt was selected on validation -> validation numbers are mildly optimistic, test is clean",
        conditioner="fitted with the baseline 'proposed' run on train, checkpoint selected on val SI-SDRi (epoch 90)",
        node_split_in_config="VAL_TRIALS" in node_cfg and "TEST_TRIALS" in node_cfg)
    out = ROOT / cfg["paths"]["results"] / "audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
