"""Frozen pretrained components, loaded from their own folders: NODE_V2 (EEG) and DAC 16 kHz (speech).

The repository's flat folders all define modules named config / data / model, so each folder is imported in
isolation and the shadowed module names are restored afterwards.
"""
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
_SHADOW = ("config", "data", "model", "metrics")


def load_cfg(path=None):
    with open(path or Path(__file__).with_name("config.yaml")) as f:
        return yaml.safe_load(f)


def load_folder(folder, names):
    saved = {n: sys.modules.pop(n) for n in _SHADOW if n in sys.modules}
    path = str(ROOT / "src" / folder)
    sys.path.insert(0, path)
    try:
        return {n: importlib.import_module(n) for n in names}
    finally:
        sys.path.remove(path)
        for n in _SHADOW:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def param_digest(module):
    """Order-stable fingerprint of all parameters and buffers (detects any change to a frozen model)."""
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def freeze(module):
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


# ================================================================ EEG: NODE_V2 (side-aware conv + fs)
class NodeV2:
    """Frozen NODE_V2 encoder incl. its subject adapters. Whole 60 s trials, outputs at 64 Hz from t = 0."""

    def __init__(self, ckpt, device="cpu"):
        m = load_folder("NODE_V2", ["config", "data", "model"])
        self.C, self.data_mod = m["config"], m["data"]
        self.ckpt = Path(ckpt)
        ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        want = dict(time="conv", switch="fs", side="aware", stage=2)
        got = {k: ck.get(k) for k in want}
        if got != want:
            raise ValueError(f"{ckpt}: expected {want}, found {got}")
        self.meta = {k: ck.get(k) for k in ("run", "stage", "time", "switch", "side", "seed")}
        self.store = self.data_mod.Store(need_audio=False)
        system = m["model"].System(len(self.store.subjects), self.store.n_feat, ck["time"], ck["switch"],
                                   bool(ck.get("probe_eeg", 1)), ck["side"])
        system.load_state_dict(ck["model"], strict=True)
        self.enc = freeze(system.enc.to(device))
        self.device = device

    @torch.no_grad()
    def __call__(self, listens, eeg_from=None):
        b = self.store.full_batch(listens, eeg_from=eeg_from)
        eeg = torch.from_numpy(b["eeg"]).to(self.device)
        subj = torch.from_numpy(b["subj"]).to(self.device)
        enc = self.enc
        x = enc.adapter(eeg, subj)
        zf, _ = enc.gru_f(enc.time(x))
        slow = enc.switch(zf)[0]
        return dict(e_full=enc.head_e(zf), zf=zf, slow=slow, haz_full=enc.hazard(slow)[..., 0],
                    ear=enc.ear(eeg, zf))


# ================================================================ speech: DAC 16 kHz, all 12 codebooks
def frozen_dac(device="cuda", n_q=12):
    m = load_folder("switch_tse", ["config", "model"])

    class FrozenDAC12(m["model"].FrozenDAC):
        """switch_tse's FrozenDAC (encoder, delay calibration, aligned decode) with all n_q codebooks."""
        N_Q = n_q

        def _decode_raw(self, z):
            z_q, *_ = self.dac.quantizer(z, self.N_Q)
            return self.dac.decode(z_q).squeeze(1)

        @torch.no_grad()
        def decode_continuous(self, z, length):
            y = self.dac.decode(z).squeeze(1)
            y = torch.nn.functional.pad(y, (self.delay, 0)) if self.delay > 0 else y[:, -self.delay:]
            return torch.nn.functional.pad(y[:, :length], (0, max(0, length - y.shape[-1])))

    return FrozenDAC12(device)


def si_sdr_np(est, ref, eps=1e-8):
    a = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    t = a * ref
    return 10 * np.log10((np.dot(t, t) + eps) / (np.dot(est - t, est - t) + eps))
