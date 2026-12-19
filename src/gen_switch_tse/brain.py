"""Brain side of NeuroDAC-Flow.

Two decoders are supported:
  * NODE_V2 matcher + stay/switch filter (the original implementation below).
  * SGAD's LOAO FCTNet + causal HSMM probabilities, aligned to the NeuroDAC decision grid.  FCTNet predicts
    attended left/right side, which is mapped to the stable male/female generator slots using AASD trial metadata.

Copied from src/switch_tse (switch.py, evaluate.py), reused as they are:
    listens      cache/Encoder_NODE/listens.json (179/184 segments per subject x EEG trial), the shared split
    hazard       NODE_V2's EEG switch hazard on the 0.25 s decision grid (switch_tse v2 evidence_<LOOP_RUN>.npz)
    filter       switch_tse's stay/switch semi-Markov filter, fitted on the VALIDATION listens with NODE_V2 margins of
                 the two clean talkers (filter_<LOOP_RUN>_node.pt), thresholds theta / refractory / gamma chosen on
                 validation (switch_oracle_<LOOP_RUN>_node.json). Not refitted here (design step D is future work).
    margin       NODE_V2's matcher score of voice A minus voice B over the last 2 s, from the normalised 28-band
                 Mel of the last 4 s of both voices (exactly switch_tse's loop margin, with A / B instead of
                 output / remainder)
The filter runs in the "played voice" frame: index 0 = the listener attends the voice being played. A commit flips
the played voice (A <-> B) and the posterior with it.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

import config as C
from data import load_norm, mel128, mel_stats


# ================================================================ listens and evidence
def load_listens(split=None):
    with open(C.NODE_CACHE / "listens.json") as f:
        listens = json.load(f)
    ev = np.load(C.ST_CACHE / f"evidence_{C.LOOP_RUN}.npz")
    out = []
    for l in listens:
        want = "test" if l["trial_id"] in C.TEST_TRIALS else ("val" if l["trial_id"] in C.VAL_TRIALS else "train")
        assert l["split"] == want, (l["subject"], l["trial"], l["split"], want)
        if split and l["split"] != split:
            continue
        lab = np.full(C.TRIAL_SAMPLES, -1, np.int8)
        for a, b, side in l["segments"]:
            lab[a:b] = side
        l["labels"] = lab
        key = f"{l['subject']}_t{l['trial']}"
        for name in ("haz", "target", "valid", "times"):
            l[name] = ev[f"{key}__{name}"]
        l["valid"] = l["valid"] > 0.5
        out.append(l)
    return out


def load_filter():
    sd = torch.load(C.ST_CKPT / f"filter_{C.LOOP_RUN}_node.pt", map_location="cpu",
                    weights_only=False)["Stay/switch filter + EEG hazard"]
    with open(C.ST_OUT / f"switch_oracle_{C.LOOP_RUN}_node.json") as f:
        hp = json.load(f)["Stay/switch filter + EEG hazard"]["params"]
    return {k: v.detach().cpu().numpy() for k, v in sd.items()}, hp


class LoopState:
    """Stay/switch filter for a batch of listens (index 0 = the played voice is attended)."""

    def __init__(self, B, fp):
        self.fp, A = fp, fp["h0"].shape[0]
        self.p = np.zeros((B, 2, A))
        self.p[:, :, 0] = 0.5
        self.started = False

    def step(self, haz, m):
        fp = self.fp
        if self.started:
            z = (haz - fp["haz_mu"]) / fp["haz_sd"]
            h = 1 / (1 + np.exp(-(fp["h0"][None] + (fp["w_h"] * z + fp["b_h"])[:, None])))[:, None]
            stay, leave = self.p * (1 - h), self.p * h
            new = np.zeros_like(self.p)
            new[..., 1:] = stay[..., :-1]
            new[..., -1] += stay[..., -1]
            new[..., 0] = leave.sum(-1)[:, ::-1]
            self.p = new
        self.started = True
        llr = np.clip(float(np.exp(fp["log_beta"][0])) * m, -30, 30)
        self.p = self.p * np.stack([1 / (1 + np.exp(-llr)), 1 / (1 + np.exp(llr))], 1)[..., None]
        self.p /= self.p.sum((1, 2), keepdims=True)
        return self.p[:, 1].sum(-1)                              # P(other than the played voice)

    def commit(self, i):
        self.p[i] = self.p[i, ::-1]


def guidance(p_other, gamma):
    return np.ones_like(p_other) if gamma == 0 else np.clip(1 - 2 * p_other, 0, 1) ** gamma


class FCTNetDecisions:
    """Out-of-audio-fold FCTNet + causal-HSMM posteriors exported by src/sgad/export_decisions.py.

    SGAD windows are 1 s long with a 0.2 s hop.  At a NeuroDAC decision time only windows whose right edge is
    not in the future are used, which keeps this adapter causal.  ``source`` may point at another listen for the
    shuffled-decision control; its posterior is sampled on the destination listen's time grid.
    """

    def __init__(self, path=None):
        self.path = Path(path or C.SGAD_DECISIONS)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} missing; run src/sgad/export_decisions.py")
        self.data = np.load(self.path)

    @staticmethod
    def key(l):
        # Encoder_NODE trials are zero-based; the SGAD metadata retains the MATLAB one-based trial number.
        return f"{l['subject']}_trial{l['trial'] + 1:02d}"

    def align(self, listen, source=None):
        src = source or listen
        key = self.key(src)
        starts = self.data[f"{key}__starts"].astype(np.float64)
        ends = (starts + 128.0) / C.EEG_FS
        p = self.data[f"{key}__p_right"].astype(np.float64)
        grid = listen["times"].astype(np.float64)
        idx = np.searchsorted(ends, grid, side="right") - 1
        out = np.full(len(grid), 0.5, np.float64)
        valid = idx >= 0
        out[valid] = p[np.minimum(idx[valid], len(p) - 1)]
        return out

    def batch(self, listens, sources=None):
        src = sources or listens
        if len(src) != len(listens):
            raise ValueError("sources must have one listen per destination listen")
        return np.stack([self.align(l, s) for l, s in zip(listens, src)])


def track_side(p_right, times, theta, refractory_s, gamma):
    """Hysteretic left/right tracker driven by calibrated P(right).

    Returns the played physical side, confidence gate, and posterior probability of the side not being played.
    The first side is chosen from the first posterior rather than randomly because FCTNet is side-aware.
    """
    p_right = np.asarray(p_right, np.float64)
    side = int(p_right[0] >= 0.5)
    last = -1e9
    played = np.empty(len(p_right), np.int8)
    p_other = np.empty(len(p_right), np.float64)
    for j, (t, pr) in enumerate(zip(times, p_right)):
        po = pr if side == 0 else 1 - pr
        if po > theta and t - last >= refractory_s:
            side, last, po = 1 - side, t, 1 - po
        played[j], p_other[j] = side, po
    return played, guidance(p_other, gamma), p_other


def sides_to_slots(listens, sides):
    """Map physical side (0 left, 1 right) to NeuroDAC slot (0 male, 1 female) from trial metadata."""
    out = []
    for l, s in zip(listens, sides):
        # If the male talker is on the left: left->slot 0 and right->slot 1; otherwise the mapping is reversed.
        out.append(np.asarray(s, np.int8) if l["left_gender"] == "male" else 1 - np.asarray(s, np.int8))
    return np.stack(out)


class Margin:
    """NODE_V2 margin of voice A against voice B (EEGEvidence with the trained NODE_V2 weights, as loaded)."""

    def __init__(self, device, listens_all):
        from eeg import EEGEvidence, EEGStore
        self.store = EEGStore(listens_all)
        self.net = EEGEvidence(len(self.store.subjects))
        self.net.load_node_v2()
        self.net = self.net.to(device).eval()
        self.mu, self.sd = mel_stats()
        self.device, self.win, self.lag = device, int(C.DEC_WIN_S * C.MODEL_FS), C.MAX_LAG

    @torch.no_grad()
    def set_listens(self, listens, eeg_from=None):
        """eeg_from: listens whose EEG is used instead (shuffled-EEG control)."""
        src = eeg_from or listens
        eeg = np.stack([self.store.eeg[l["subject"]][l["trial"]].astype(np.float32) for l in src])
        subj = np.array([self.store.subj_idx[l["subject"]] for l in src])
        enc = self.net.enc(torch.from_numpy(eeg).to(self.device), torch.from_numpy(subj).to(self.device))
        self.e = enc["e_full"]                                   # (B, 3840, 64): frame j = [j/64, (j+1)/64) s

    @torch.no_grad()
    def __call__(self, va, vb, t1, times):
        """va, vb (B, 4 s) covering [t1 - 4, t1); decision times in (t1 - 1, t1] -> margins A - B (B, n_times)."""
        f = np.stack([[(mel128(x[i]) - self.mu[:, None]) / self.sd[:, None] for x in (va, vb)]
                      for i in range(len(va))])
        emb = self.net.speech(torch.from_numpy(f).float().to(self.device))       # (B, 2, 64, 256) from t1 - 4
        out = []
        for gt in times:
            f0 = int(round((gt - C.DEC_WIN_S) * C.MODEL_FS))
            s0 = f0 - self.lag - int(round((t1 - 4) * C.MODEL_FS))
            sc = self.net.matcher(self.e[:, f0:f0 + self.win], emb[..., s0:s0 + self.win + self.lag],
                                  self.win, self.win)
            out.append((sc[:, 0, 0] - sc[:, 1, 0]).float().cpu().numpy())
        return np.stack(out, 1)


# ================================================================ scoring (8 kHz, per true attention segment)
_AUDIO = {}


def audio8k(mix_file):
    """(2, N) at 8 kHz, loudness-normalised: row 0 = left talker, row 1 = right talker."""
    if mix_file not in _AUDIO:
        _AUDIO[mix_file] = resample_poly(load_norm(mix_file), C.METRIC_SR, C.SR, axis=1).astype(np.float32)
    return _AUDIO[mix_file]


def segments_of(l):
    """True attention segments >= MIN_SEG_S that start after the first decision: [(a, b, side)] at 8 kHz."""
    x = audio8k(l["mix_file"])
    n = min(x.shape[1], int(C.TRIAL_SAMPLES / C.EEG_FS * C.METRIC_SR))
    t = np.arange(n) / C.METRIC_SR
    lab = l["labels"][np.minimum((t * C.EEG_FS).astype(int), C.TRIAL_SAMPLES - 1)]
    lab = np.where(t >= l["times"][0], lab, -1)
    bounds = np.flatnonzero(np.diff(np.concatenate([[-2], lab, [-2]])) != 0)
    return [(a, b, int(lab[a])) for a, b in zip(bounds[:-1], bounds[1:])
            if lab[a] >= 0 and b - a >= C.MIN_SEG_S * C.METRIC_SR]


def _switches(side, valid, times):
    return [(times[n], side[n]) for n in range(1, len(side)) if valid[n] and valid[n - 1] and side[n] != side[n - 1]]


def decision_metrics(listens, mems):
    """mems: per listen, the played talker per decision step (0 = left, 1 = right)."""
    corr, sides, n_match, n_pred, n_gt, lat = [], [], 0, 0, 0, []
    for l, mem in zip(listens, mems):
        v, true = l["valid"], (l["target"] < 0.5).astype(int)
        corr.append((mem == true)[v]); sides.append(true[v])
        gt, pr = _switches(true, v, l["times"]), _switches(mem, np.ones_like(v), l["times"])
        used = set()
        for tg, sg in gt:
            for k, (tp, spd) in enumerate(pr):
                if k not in used and tg <= tp <= tg + C.SWITCH_TOL_S and spd == sg:
                    used.add(k); lat.append(tp - tg)
                    break
        n_match, n_pred, n_gt = n_match + len(used), n_pred + len(pr), n_gt + len(gt)
    corr, sides = np.concatenate(corr), np.concatenate(sides)
    per = {s: float(corr[sides == s].mean()) for s in (0, 1)}
    return dict(acc=float(np.mean([per[0], per[1]])), acc_left=per[0], acc_right=per[1],
                sw_f1=2 * n_match / max(n_pred + n_gt, 1), switches_per_trial=n_pred / len(listens),
                false_per_trial=(n_pred - n_match) / len(listens), true_per_trial=n_gt / len(listens),
                delay_s=float(np.mean(lat)) if lat else float("nan"))
