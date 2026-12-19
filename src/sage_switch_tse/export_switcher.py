"""Stage 2 of the full model: fit the SAGE switching module's filter + soft gate on the VALIDATION listens and export it for
the closed loop (tse/sage_loop.py). The detector (train.py) is already trained; its p_sw / uncertainty on the decision grid come
from cache/signals_final.npz. Matching evidence in the closed loop is NODE_V2's margin of the extracted stream against the
remainder (the only evidence the loop can compute from its own output), so the filter is fitted with that evidence only.
    python export_switcher.py  -> results/switcher_sage.json
"""
import json
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True
import config as C
import data as D
import evaluate as E


def main():
    listens = D.load_evidence(D.load_listens())
    sig = np.load(C.CACHE_DIR / "signals_final.npz")
    idx = {k: i for i, k in enumerate(sig["keys"])}
    for l in listens:
        i = idx[f"{l['subject']}_t{l['trial']}"]
        p, u = sig["p"][i], sig["u"][i]
        l["sage_p"], l["sage_unc"] = p, u
        l["sage_logit"] = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    res, filt = E.run_variant("SAGE-switch (p_sw hazard + uncertainty + soft gate), NODE_V2 margin", ["sage_logit"], "sage_unc",
                              train, val, test, soft=True, ev_keys=("node_margin",))
    f = {k: v.detach().cpu().numpy().tolist() for k, v in filt.state_dict().items()}
    out = dict(filter=f, params=res["params"], gate=res["gate_params"], oracle_extractor_test=dict(
        decisions=res["decisions"], hard=res["oracle_hard"], gated=res["oracle_gated"]))
    (C.OUT_DIR / "switcher_sage.json").write_text(json.dumps(out, indent=1, default=float))
    print("saved", C.OUT_DIR / "switcher_sage.json", res["params"], res["gate_params"])


if __name__ == "__main__":
    main()
