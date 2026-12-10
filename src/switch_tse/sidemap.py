"""Option A switching module: side-aware NODE_V2 + a 4-state filter that learns the side map from the EEG.

    python sidemap.py --export      # side-aware evidence for every listen -> cache/switch_tse/v2/evidence_sidemap.npz
    python sidemap.py               # fit on validation, test with a perfect extractor -> results/switch_tse/v2/
                                    #   sidemap_oracle.md / .json, filter -> checkpoints/switch_tse/v2/sidemap_filter.pt

Input is a mono mixture, so nothing in the audio says which voice was on which side. The side-aware encoder
(C.SIDE_RUN, the ONE EEG encoder) gives three signals every 0.25 s:
    ear      attended-ear logit (> 0 = right ear), signed band-power lateralization: strong, but says nothing about voices
    margin   matcher score(voice A) - score(voice B) over the last 2 s: links the EEG to a voice, but weak
    haz      switch hazard ("when")
The filter's hidden state is (attended ear, side map, dwell age); the map ("A is on the left" / "A is on the right")
never changes within a trial and starts at 50/50, so it is learned from the EEG over the trial: the voice attended
is A when (ear L, map A=L) or (ear R, map A=R).

    transition  the ear switches with P = sigmoid(h0[age] + w_h * h(t) + b_h) (as switch.StaySwitchFilter); map fixed
    evidence    ear:    llr_e = beta_e * (-ear) + b_e         (> 0 favours the left ear)
                voice:  llr_v = beta_m * margin_AB             (> 0 favours voice A)
    output      P(attend A), P(left ear), P(map: A is left)

Perfect-extractor test (clean, loudness-normalised streams; the same memory / commit / guidance as switch.py):
A = the left talker in every listen. The filter is symmetric in A / B (map prior 50/50, no map term in the
evidence), so this naming gives exactly the same posteriors as any other. Variants: Option A (map learned), map
known (upper bound for the side information), ear only with the map known, matcher only (convside's own margin).
Weights fitted on the validation listens (BCE of P(attend A) and of P(left ear)); theta / refractory / gamma by
switch.select on validation, as for the side-blind filter.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

import config as C
import switch as S

TAG = C.SIDEMAP_TAG
EV_PATH = C.CACHE_DIR / f"evidence_{TAG}.npz"
CHECK_S = (10, 20, 30, 40, 50, 58)                              # map diagnostics at these trial times


# ================================================================ evidence of the side-aware encoder
@torch.no_grad()
def export(device="cuda", batch=12):
    from data import load_mel_norm
    from eeg import EEGEvidence, EEGStore, decision_targets, decision_times
    from switching import full_batch
    listens = S.load_listens()
    store = EEGStore(listens)
    net = EEGEvidence(len(store.subjects), side_aware=True)
    print(f"loaded {net.load_node_v2(run=C.SIDE_RUN)}")
    net.to(device).eval()
    mel, times, out = load_mel_norm(), decision_times(), {}
    for i in range(0, len(listens), batch):
        chunk = listens[i:i + batch]
        eeg, sp, lab, subj = (torch.from_numpy(v).to(device) for v in full_batch(store, mel, chunk))
        _, margin, haz, ear = net.evidence_side(eeg, subj, sp)
        target, valid = decision_targets(lab, margin.shape[1])
        for j, l in enumerate(chunk):
            key = f"{l['subject']}_t{l['trial']}"
            for name, v in dict(margin=margin, haz=haz, ear=ear, target=target, valid=valid).items():
                out[f"{key}__{name}"] = v[j].float().cpu().numpy()
            out[f"{key}__times"] = times
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EV_PATH, **out)
    print(f"-> {EV_PATH} ({len(listens)} listens)")


def load(path=EV_PATH):
    ev = np.load(path)
    listens = S.load_listens()
    for l in listens:
        key = f"{l['subject']}_t{l['trial']}"
        for name in ("margin", "haz", "ear", "target", "valid", "times"):
            l[name] = ev[f"{key}__{name}"]
        l["valid"] = l["valid"] > 0.5
    return listens


def tensors(listens, device):
    return {k: torch.from_numpy(np.stack([l[k] for l in listens]).astype(np.float32)).to(device)
            for k in ("margin", "ear", "haz", "target", "valid")}


# ================================================================ the 4-state filter
ATTEND_A = torch.tensor([[1.0, 0.0], [0.0, 1.0]])               # [ear L/R, map A=L / A=R] -> attended voice is A


class SideMapFilter(nn.Module):
    def __init__(self, h0_logits, haz_mean, haz_std, beta_e0, beta_m0, use_ear=True, use_matcher=True):
        super().__init__()
        self.register_buffer("h0_init", torch.as_tensor(h0_logits))
        self.h0 = nn.Parameter(torch.as_tensor(h0_logits).clone())
        self.w_h = nn.Parameter(torch.zeros(()))
        self.b_h = nn.Parameter(torch.zeros(()))
        self.log_beta_e = nn.Parameter(torch.tensor(float(np.log(beta_e0))), requires_grad=use_ear)
        self.b_e = nn.Parameter(torch.zeros(()), requires_grad=use_ear)
        self.log_beta_m = nn.Parameter(torch.tensor(float(np.log(beta_m0))), requires_grad=use_matcher)
        self.use_ear, self.use_matcher = use_ear, use_matcher
        self.register_buffer("haz_mu", torch.tensor(float(haz_mean)))
        self.register_buffer("haz_sd", torch.tensor(float(haz_std)))
        self.register_buffer("attend_a", ATTEND_A.clone())

    def forward(self, margin, ear, haz, map_left=0.5):
        """(B, T) each -> dict of (B, T): p_a = P(attend voice A), p_ear = P(left ear), p_map = P(A is left).
        map_left: prior P(A is left); 0.5 = unknown (Option A), 1.0 = map known."""
        B, T = margin.shape
        z = (haz - self.haz_mu) / self.haz_sd
        h = torch.sigmoid(self.h0[None, None] + (self.w_h * z + self.b_h)[..., None])        # (B, T, A)
        le = (self.log_beta_e.exp() * (-ear) + self.b_e) if self.use_ear else torch.zeros_like(ear)
        lv = (self.log_beta_m.exp() * margin) if self.use_matcher else torch.zeros_like(margin)
        le, lv = le.clamp(-30, 30), lv.clamp(-30, 30)
        M = self.attend_a[None, :, :, None]
        p = margin.new_zeros(B, 2, 2, self.h0.numel())
        p[:, :, 0, 0] = 0.5 * map_left
        p[:, :, 1, 0] = 0.5 * (1 - map_left)
        out = {k: [] for k in ("p_a", "p_ear", "p_map")}
        for t in range(T):
            if t:
                ht = h[:, t][:, None, None]
                stay, leave = p * (1 - ht), p * ht
                new = torch.zeros_like(p)
                new[..., 1:] = stay[..., :-1]
                new[..., -1] = new[..., -1] + stay[..., -1]
                new[..., 0] = leave.sum(-1).flip(1)                # the ear flips; the map stays
                p = new
            em_e = torch.stack([torch.sigmoid(le[:, t]), torch.sigmoid(-le[:, t])], 1)[:, :, None, None]
            pa, pb = torch.sigmoid(lv[:, t])[:, None, None, None], torch.sigmoid(-lv[:, t])[:, None, None, None]
            p = p * em_e * (M * pa + (1 - M) * pb)
            p = p / p.sum((1, 2, 3), keepdim=True).clamp_min(1e-30)
            q = p.sum(-1)                                        # (B, ear, map)
            out["p_a"].append((q * self.attend_a).sum((1, 2)))
            out["p_ear"].append(q[:, 0].sum(-1))
            out["p_map"].append(q[:, :, 0].sum(-1))
        return {k: torch.stack(v, 1) for k, v in out.items()}

    def regulariser(self):
        d = self.h0 - self.h0_init
        return C.H0_REG * (d ** 2).mean() + C.SMOOTH_REG * ((self.h0[1:] - self.h0[:-1]) ** 2).mean()

    def params(self):
        return dict(beta_e=float(self.log_beta_e.exp()) if self.use_ear else 0.0, b_e=float(self.b_e),
                    beta_m=float(self.log_beta_m.exp()) if self.use_matcher else 0.0,
                    w_h=float(self.w_h), b_h=float(self.b_h))


MAIN = "Option A: ear + matcher, side map learned"             # the variant the closed loop uses


def _sig(x):
    return 1 / (1 + np.exp(-x))


class SideLoopState:
    """SideMapFilter one step at a time (numpy), for the closed loop (evaluate.py --switch sidemap).
    fp: the fitted filter's state dict as numpy arrays."""

    def __init__(self, B, fp, map_left=0.5):
        self.fp, self.started = fp, False
        self.M = fp["attend_a"][None, :, :, None]
        self.p = np.zeros((B, 2, 2, fp["h0"].shape[0]))
        self.p[:, :, 0, 0] = 0.5 * map_left
        self.p[:, :, 1, 0] = 0.5 * (1 - map_left)

    def step(self, haz, ear, m_a):
        """haz, ear, m_a (B,) at this decision -> P(attend A) (B,), P(A is left) (B,)."""
        fp = self.fp
        if self.started:
            z = (haz - fp["haz_mu"]) / fp["haz_sd"]
            h = _sig(fp["h0"][None] + (fp["w_h"] * z + fp["b_h"])[:, None])[:, None, None]
            stay, leave = self.p * (1 - h), self.p * h
            new = np.zeros_like(self.p)
            new[..., 1:] = stay[..., :-1]
            new[..., -1] += stay[..., -1]
            new[..., 0] = leave.sum(-1)[:, ::-1]                 # the ear flips; the map stays
            self.p = new
        self.started = True
        le = np.clip(np.exp(fp["log_beta_e"]) * (-ear) + fp["b_e"], -30, 30)
        lv = np.clip(np.exp(fp["log_beta_m"]) * m_a, -30, 30)
        em_e = np.stack([_sig(le), _sig(-le)], 1)[:, :, None, None]
        pa, pb = _sig(lv)[:, None, None, None], _sig(-lv)[:, None, None, None]
        self.p = self.p * em_e * (self.M * pa + (1 - self.M) * pb)
        self.p /= np.maximum(self.p.sum((1, 2, 3), keepdims=True), 1e-300)
        q = self.p.sum(-1)
        return (q * fp["attend_a"]).sum((1, 2)), q[:, :, 0].sum(-1)


def lda_slope(x, target, valid):
    """Symmetric LDA slope of x for target > 0.5 vs < 0.5 (the initial evidence weight)."""
    a, b = (target > 0.5) & valid, (target < 0.5) & valid
    sd2 = 0.5 * (x[a].var() + x[b].var())
    return float(max((x[a].mean() - x[b].mean()) / sd2, 1e-2))


def fit(train, val, map_left, use_ear, use_matcher, device):
    h0, dwell = S.gamma_hazard_logits(train)
    haz = np.concatenate([l["haz"] for l in train])
    v = tensors(val, device)
    tg, vd = v["target"], v["valid"].float()
    filt = SideMapFilter(h0, haz.mean(), haz.std(), lda_slope(-v["ear"], tg, vd > 0) / 2,
                         lda_slope(v["margin"], tg, vd > 0) / 2, use_ear, use_matcher).to(device)
    opt = torch.optim.Adam([p for p in filt.parameters() if p.requires_grad], lr=C.FIT_LR)
    for step in range(C.FIT_STEPS):
        o = filt(v["margin"], v["ear"], v["haz"], map_left)
        loss = S.bce(o["p_a"], tg, vd) + (S.bce(o["p_ear"], tg, vd) if use_ear else 0) + filt.regulariser()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == C.FIT_STEPS - 1:
            print(f"    step {step:3d}  loss {loss.item():.4f}  " +
                  "  ".join(f"{k} {x:+.3f}" for k, x in filt.params().items()), flush=True)
    return filt.eval(), dwell


@torch.no_grad()
def posteriors(filt, listens, map_left, device):
    t = tensors(listens, device)
    return {k: v.cpu().numpy() for k, v in filt(t["margin"], t["ear"], t["haz"], map_left).items()}


# ================================================================ evaluation (perfect extractor)
def map_diagnostics(test, p_map):
    """A = left talker, so the map is right when P(A is left) > 0.5. Per checkpoint time over the test listens."""
    times = test[0]["times"]
    out = {}
    for s in CHECK_S:
        j = min(int(np.searchsorted(times, s)), len(times) - 1)
        pm = p_map[:, j]
        out[f"{s}s"] = dict(mean_p_correct=float(pm.mean()), correct=float((pm > 0.5).mean()),
                            locked_correct=float((pm > 0.9).mean()), locked_wrong=float((pm < 0.1).mean()))
    return out


def accuracy_by_half(test, p_a):
    out = {}
    for name, lo, hi in (("first_half", 0, 30), ("second_half", 30, 61)):
        corr = []
        for l, p in zip(test, p_a):
            sel = l["valid"] & (l["times"] >= lo) & (l["times"] < hi)
            y = l["target"][sel] > 0.5
            corr.append(((p[sel] > 0.5) == y))
        c = np.concatenate(corr)
        out[name] = float(c.mean())
    return out


def run_variant(name, filt, val, test, map_left, device):
    pv, pt = posteriors(filt, val, map_left, device), posteriors(filt, test, map_left, device)
    hp = S.select(val, pv["p_a"])                               # p_a = P(attend the left talker), A = left
    tracks = [S.memory_track(p, l["times"], hp["theta"], hp["refractory_s"]) for l, p in zip(test, pt["p_a"])]
    mems = [m for m, _ in tracks]
    res = dict(params=hp, filter=filt.params(), decisions=S.decision_metrics(test, mems, pt["p_a"]),
               posterior_acc_by_half=accuracy_by_half(test, pt["p_a"]),
               oracle_hard=S.oracle_sisdr(test, mems, [np.ones_like(m, float) for m in mems]),
               oracle_gated=S.oracle_sisdr(test, mems, [S.guidance(po, hp["gamma"]) for _, po in tracks]))
    if map_left == 0.5 and filt.use_ear and filt.use_matcher:
        res["map"] = map_diagnostics(test, pt["p_map"])
    d = res["decisions"]
    print(f"  {name}: acc {100 * d['acc']:.1f} %  Sw-F1 {d['sw_f1']:.3f}  false/trial {d['false_per_trial']:.1f}  "
          f"hard {res['oracle_hard']['si_sdri']:+.2f} dB  gated {res['oracle_gated']['si_sdri']:+.2f} dB  ({hp})",
          flush=True)
    return res


def table(results, source=f"side-aware NODE_V2 `{C.SIDE_RUN}`"):
    rows = ["## Option A switching module with a perfect extractor (" + source + ", mono mixture; test listens)", "",
            "Memory accuracy = the talker in memory is the attended one (balanced over attend-left / attend-right). "
            "Output = (1 - w) mixture + w memory talker (clean), SI-SDRi per true attention segment at 8 kHz.", "",
            "| Decision layer | Accuracy | Attend-right | 1st half | 2nd half | Sw-F1 | False switches / trial | "
            "Switches / trial | Hard SI-SDRi (dB) | Gated SI-SDRi (dB) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        d = r["decisions"]
        h = r.get("posterior_acc_by_half", {})
        f = lambda k: f"{100 * h[k]:.1f} %" if k in h else "–"
        gated = f"{r['oracle_gated']['si_sdri']:+.2f}" if "oracle_gated" in r else "–"
        rows.append(f"| {name} | {100 * d['acc']:.1f} % | {100 * d['acc_right']:.1f} % | {f('first_half')} | "
                    f"{f('second_half')} | {d['sw_f1']:.3f} | {d['false_per_trial']:.1f} | {d['switches_per_trial']:.1f} | "
                    f"{r['oracle_hard']['si_sdri']:+.2f} | {gated} |")
    rows += ["", "1st / 2nd half: accuracy of the posterior P(attend A) > 0.5 in seconds 0-30 / 30-60 of the trial."]
    main = next((r for r in results.values() if "map" in r), None)
    if main:
        rows += ["", "**Side map (Option A), test listens:** P(map correct) over the trial", "",
                 "| Time | Mean P(correct) | Map correct (P > 0.5) | Locked correct (P > 0.9) | Locked wrong (P < 0.1) |",
                 "|---|---|---|---|---|"]
        for k, v in main["map"].items():
            rows.append(f"| {k} | {v['mean_p_correct']:.2f} | {100 * v['correct']:.0f} % | "
                        f"{100 * v['locked_correct']:.0f} % | {100 * v['locked_wrong']:.0f} % |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--device", default="cuda", help="cuda (default; queue with queue_gpu.sh when the GPU is busy)")
    ap.add_argument("--evidence", default=str(EV_PATH), help="evidence file (default: convside, written by --export);"
                    " e.g. ../../cache/fctside/evidence_fctside.npz")
    ap.add_argument("--tag", default=TAG, help="output name: results/.../<tag>_oracle.*, checkpoints/.../<tag>_filter.pt")
    args = ap.parse_args()
    if args.export:
        export(args.device)
        return
    torch.manual_seed(C.SEED)
    device = args.device
    listens = load(args.evidence)
    train, val, test = ([l for l in listens if l["split"] == s] for s in ("train", "val", "test"))
    print(f"{len(train)} train / {len(val)} val / {len(test)} test listens")
    variants = [("Option A: ear + matcher, side map learned", 0.5, True, True),
                ("Side map known (upper bound of the side information)", 1.0, True, True),
                ("Ear head only, side map known", 1.0, True, False),
                ("Matcher only (convside margin, side-blind use)", 0.5, False, True)]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    parts, filt_path = C.OUT_DIR / f"{args.tag}_oracle_parts.json", C.CKPT_DIR / f"{args.tag}_filter.pt"
    results = json.load(open(parts)) if parts.exists() else {}         # finished variants are kept on a restart
    filters = torch.load(filt_path, map_location="cpu", weights_only=False) if filt_path.exists() else {}
    for name, map_left, use_ear, use_matcher in variants:
        if name in results and name in filters:
            print(f"{name}: done, skipped")
            continue
        print(f"fitting {name}")
        filt, dwell = fit(train, val, map_left, use_ear, use_matcher, device)
        filters[name] = {k: v.cpu() for k, v in filt.state_dict().items()}
        results[name] = run_variant(name, filt, val, test, map_left, device)
        results[name]["dwell_prior"] = dwell
        with open(parts, "w") as f:
            json.dump(results, f, indent=1)
        torch.save(filters, filt_path)
    results["Oracle labels"] = dict(decisions=S.decision_metrics(test, [(l["target"] < 0.5).astype(int) for l in test]),
                                    oracle_hard=S.oracle_sisdr(test, [(l["target"] < 0.5).astype(int) for l in test],
                                                               [np.ones(len(l["times"])) for l in test]))
    base = C.OUT_DIR / f"{args.tag}_oracle"
    with open(base.with_suffix(".json"), "w") as f:
        json.dump(results, f, indent=1)
    text = table(results) if args.evidence == str(EV_PATH) else table(results, f"evidence `{args.evidence}`")
    base.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n-> {base}.md / .json")


if __name__ == "__main__":
    main()
