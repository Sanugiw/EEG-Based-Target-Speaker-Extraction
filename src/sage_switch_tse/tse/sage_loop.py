"""Closed loop of the FULL model: switch_tse's extraction pipeline (flow-matching DAC generator + learned refiner, vendored
unchanged in this folder) with the SAGE switching module in place of switch_tse's stay/switch block. No oracle extractor.

    cd src/sage_switch_tse/tse
    PYTHONDONTWRITEBYTECODE=1 ../../../.venv/bin/python sage_loop.py --refiner --no_oracle           # 144 test listens, ~1 h
    ... sage_loop.py --refiner --no_oracle --max_listens 2 --tag smoke                                  # quick check

SAGE switching module, as the loop uses it (all causal, one step per 0.25 s):
  EEG -> SAGE-switch detector (trained in ../train.py) -> p_sw(t), uncertainty u(t)   [precomputed: EEG only, no feedback]
  hazard   h = sigmoid(h0[age] + w * z(logit p_sw) * exp(-kappa u) + b)                [filter fitted on validation]
  evidence NODE_V2 margin of the extracted stream against the remainder (computed online by the loop, as in switch_tse)
  commit   P(other talker) > theta  ->  memory = the remainder (as switch_tse);  output = (1 - w) mixture + w stream,
           w = soft gate of the filter's belief (SAGE: sigmoid(alpha / tau), tau = tau0 + lambda p_sw + mu u)
Everything else (start, 1 s blocks, memory, refiner, metrics) is evaluate.py of switch_tse (one edited line: the weight).
"""
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
import config as C
import evaluate as E

HERE = C.HERE


def softplus(x):
    return np.log1p(np.exp(x))


class SageState(E.LoopState):
    """Stay/switch filter in the memory frame (index 0 = the memory talker is attended) with SAGE's uncertainty trust."""

    def step(self, haz, unc, m):
        fp = self.fp
        if self.started:
            z = (haz - fp["haz_mu"][0]) / fp["haz_sd"][0]
            z = z * np.exp(-softplus(fp["kappa"][0]) * unc)
            h = 1 / (1 + np.exp(-(fp["h0"][None] + (fp["w_h"][0] * z + fp["b_h"])[:, None])))[:, None]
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
        return self.p[:, 1].sum(-1)


class SageSwitcher:
    def __init__(self, listens, cfg, sig):
        fp = {k: np.asarray(v, np.float64) for k, v in cfg["filter"].items()}
        self.state, self.gate = SageState(len(listens), fp), cfg["gate"]
        self.hp = dict(cfg["params"], gamma=cfg["gate"]["gamma"])
        idx = {k: i for i, k in enumerate(sig["keys"])}
        rows = [idx[f"{l['subject']}_t{l['trial']}"] for l in listens]
        p = np.clip(sig["p"][rows], 1e-5, 1 - 1e-5)
        self.p_sw, self.unc = p, sig["u"][rows]
        self.haz = np.log(p / (1 - p))                           # logit p_sw, on switch_tse's decision grid
        self.po = np.full(p.shape, np.nan)                       # P(other) as the gate saw it, per step (logged)

    def step(self, j, margin):                                   # margin: memory stream - remainder
        return self.state.step(self.haz[:, j], self.unc[:, j], margin)      # -> P(other)

    def commit(self, i):
        self.state.commit(i)

    def weight(self, j, p_other):                                # SAGE soft gate on the filter's belief
        g = self.gate
        self.po[:, j] = p_other
        po = np.clip(p_other, 1e-4, 1 - 1e-4)
        tau = g["tau0"] + g["lam"] * self.p_sw[:, j] + g["mu"] * self.unc[:, j]
        gate = 1 / (1 + np.exp(-np.log((1 - po) / po) / tau))
        return np.ones_like(gate) if g["gamma"] == 0 else np.clip(2 * gate - 1, 0, None) ** g["gamma"]


class SageMargin(E.SwitchMargin):
    """NODE_V2's margin of any two streams (as in switch_tse); the switcher is SAGE's."""

    def make_switcher(self, listens):
        cfg = json.load(open(HERE / "results" / "switcher_sage.json"))
        self.last = SageSwitcher(listens, cfg, np.load(HERE / "cache" / "signals_final.npz"))
        return self.last


if __name__ == "__main__":
    E.loop_run = lambda: "node_pretrained"                      # NODE_V2 as loaded (no Stage-1 module in this model)
    E.SwitchMargin = SageMargin
    E.main()
