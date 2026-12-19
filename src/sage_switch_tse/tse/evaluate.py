"""Closed-loop evaluation of the TSE module on the test listens (8 kHz: SI-SDR, SI-SDRi, STOI, PESQ narrow-band).

    python evaluate.py --refiner                       # closed loop on whole test listens, + the learned refiner
    python evaluate.py --max_listens 4 --refiner       # quick check
    (generator alone with a correct memory: memgen.py --eval; with the refiner: refiner.py --eval)

The mixture is the sum of the talkers at the loudness levels configured in data.py.
Every test listen is streamed in 1 s blocks from t = 4 s (the switching module's first decision):
  start:     C.START = "random": a probe extraction of [0, 4) s with the mixture as memory gives one talker (s) and
             the other (x - s); the memory starts as ONE OF THEM AT RANDOM (seeded per listen), so loudness or voice
             type cannot pick the first talker. "mixture": the mixture's last 3 s.
  block:     sample the 4 s window [t - 3, t + 1) with the memory c (conditional estimate s_c), keep its newest
             second (50 ms cross-fade)
  memory:    c = DAC latents of 3 s: the last 3 s of s_c while staying; after a commit the last 3 s of x - s_c,
             then no refresh for MEM_PAUSE_S
  feedback:  the switching margin (NODE_V2 encoder + speech tower + matcher) of s_c against x - s_c at each
             0.25 s step, from the normalised Mel of the last 4 s
  filter:    the stay/switch filter, scalars refitted on validation (switch.py), one step every 0.25 s; commit when
             P(other) > theta after the refractory time
  output:    (1 - w) x + w s_c, w = max(0, 1 - 2 P(other)) ** gamma (gated) or 1 (hard); also the fixed mask
             post-filter and (--refiner) the learned refiner of the same streams.
Also "oracle memory": the clean last 3 s of the truly attended talker (upper bound of the switching). Scored per true
attention segment after 4 s against the attended talker. Memory accuracy: the memory audio is classified as the
clean talker it correlates with most.
"""
import argparse
import json
import zlib

import numpy as np
import torch
from scipy.signal import resample_poly

import config as C
import switch as S
from data import load_norm, mel128, mel_stats
from model import FrozenDAC, LatentNorm, load_generator, postfilter, sample


# ================================================================ metrics
def to8k(x):
    return resample_poly(x, C.METRIC_SR, C.SR).astype(np.float32)


def sdr8(est, ref):
    e, r = est - est.mean(), ref - ref.mean()
    proj = (e @ r) / (r @ r + 1e-8) * r
    return float(10 * np.log10((proj @ proj + 1e-8) / ((e - proj) @ (e - proj) + 1e-8)))


def quality(est, ref):
    """STOI and narrow-band PESQ at 8 kHz (nan if PESQ cannot score the segment)."""
    from pesq import pesq
    from pystoi import stoi
    q = dict(stoi=float(stoi(ref, est, C.METRIC_SR)))
    try:
        q["pesq"] = float(pesq(C.METRIC_SR, ref, est, "nb"))
    except Exception:
        q["pesq"] = float("nan")
    return q


def summary(rows, keys):
    """rows: list of dicts with "<key>_si_sdr", "<key>_stoi", "<key>_pesq" and "mix_si_sdr"."""
    cap = C.SI_SDR_CAP
    mix = np.clip([r["mix_si_sdr"] for r in rows], -cap, cap)
    out = dict(n=len(rows), mixture=dict(si_sdr=float(mix.mean()), stoi=float(np.nanmean([r["mix_stoi"] for r in rows])),
                                         pesq=float(np.nanmean([r["mix_pesq"] for r in rows]))))
    for k in keys:
        v = np.clip([r[f"{k}_si_sdr"] for r in rows], -cap, cap)
        out[k] = dict(si_sdr=float(v.mean()), si_sdri=float((v - mix).mean()),
                      stoi=float(np.nanmean([r[f"{k}_stoi"] for r in rows])),
                      pesq=float(np.nanmean([r[f"{k}_pesq"] for r in rows])))
        if f"{k}_other" in rows[0]:
            out[k]["acc"] = float(np.mean([r[f"{k}_si_sdr"] > r[f"{k}_other"] for r in rows]))
    return out


def score(est, ref, other, prefix):
    q = quality(est, ref)
    r = {f"{prefix}_si_sdr": sdr8(est, ref), f"{prefix}_stoi": q["stoi"], f"{prefix}_pesq": q["pesq"]}
    if other is not None:
        r[f"{prefix}_other"] = sdr8(est, other)
    return r


# ================================================================ closed loop
def loop_run():
    """Evidence for the closed loop (C.LOOP_RUN = "auto"): the Stage-1 module (SWITCH_RUN) or the NODE_V2 copy as
    loaded ("node_pretrained"), whichever refitted filter has the lower validation NLL (switch.py results)."""
    if C.LOOP_RUN != "auto":
        return C.LOOP_RUN
    best = None
    for run in (C.SWITCH_RUN, "node_pretrained"):
        path = C.OUT_DIR / f"switch_oracle_{run}_{C.LOOP_EVIDENCE}.json"
        if path.exists():
            v = json.load(open(path))["Stay/switch filter + EEG hazard"].get("val_nll")
            if v is not None and (best is None or v < best[1]):
                best = (run, v)
    return best[0] if best else C.SWITCH_RUN


class SwitchMargin:
    """Margin of any two streams from eeg.py's NODE_V2 copy: Stage-1 weights (run = SWITCH_RUN) or as loaded."""

    def __init__(self, device, run):
        from switching import build, load_trained
        self.net, self.store, _ = load_trained(device) if run == C.SWITCH_RUN else build(device)
        self.net.eval()
        self.mu, self.sd = mel_stats()
        self.device, self.win, self.lag = device, int(C.DEC_WIN_S * C.MODEL_FS), 32

    @torch.no_grad()
    def set_listens(self, store, listens):
        eeg = np.stack([store.eeg[l["subject"]][l["trial"]].astype(np.float32) for l in listens])
        subj = np.array([store.subj_idx[l["subject"]] for l in listens])
        enc = self.net.sys.enc(torch.from_numpy(eeg).to(self.device), torch.from_numpy(subj).to(self.device))
        self.e = enc["e_full"]                                   # (B, 3840, 64): frame j = [j/64, (j+1)/64) s

    @torch.no_grad()
    def __call__(self, s_hat, rem, t1, times):
        """s_hat, rem (B, 4 s) covering [t1 - 4, t1); decision times in (t1 - 1, t1] -> margins (B, n_times)."""
        f = np.stack([[(mel128(x[i]) - self.mu[:, None]) / self.sd[:, None] for x in (s_hat, rem)]
                      for i in range(len(s_hat))])
        emb = self.net.sys.speech(torch.from_numpy(f).float().to(self.device))   # (B, 2, 64, 256) from t1 - 4
        out = []
        for gt in times:
            f0 = int(round((gt - C.DEC_WIN_S) * C.MODEL_FS))
            s0 = f0 - self.lag - int(round((t1 - 4) * C.MODEL_FS))
            sc = self.net.sys.matcher(self.e[:, f0:f0 + self.win], emb[..., s0:s0 + self.win + self.lag],
                                      self.win, self.win)
            out.append((sc[:, 0, 0] - sc[:, 1, 0]).float().cpu().numpy())
        return np.stack(out, 1)

    def make_switcher(self, listens):
        fp, hp = load_filter(self.run)
        return BlindSwitcher(LoopState(len(listens), fp), np.stack([l["haz"] for l in listens]), hp)


class SideMargin(SwitchMargin):
    """Option A (sidemap.py): the side-aware NODE_V2 copy (C.SIDE_RUN) as loaded; the same margin of s_c against
    x - s_c, and the 4-state (ear x side map) filter with the ear and hazard of the same encoder."""

    def __init__(self, device):
        from types import SimpleNamespace
        from eeg import EEGEvidence, EEGStore
        listens = S.load_listens()
        self.store = EEGStore(listens)
        evid = EEGEvidence(len(self.store.subjects), side_aware=True)
        evid.load_node_v2(run=C.SIDE_RUN)
        self.net = SimpleNamespace(sys=evid.to(device).eval())
        self.mu, self.sd = mel_stats()
        self.device, self.win, self.lag, self.run = device, int(C.DEC_WIN_S * C.MODEL_FS), 32, C.SIDEMAP_TAG

    def make_switcher(self, listens):
        import sidemap
        name = sidemap.MAIN
        sd = torch.load(C.CKPT_DIR / f"{C.SIDEMAP_TAG}_filter.pt", map_location="cpu", weights_only=False)[name]
        with open(C.OUT_DIR / f"{C.SIDEMAP_TAG}_oracle.json") as f:
            hp = json.load(f)[name]["params"]
        fp = {k: v.detach().cpu().numpy() for k, v in sd.items()}
        return SideSwitcher(sidemap.SideLoopState(len(listens), fp), np.stack([l["haz"] for l in listens]),
                            np.stack([l["ear"] for l in listens]), hp)


class BlindSwitcher:
    """Side-blind stay/switch filter in the memory frame (index 0 = the memory talker is attended)."""

    def __init__(self, state, haz, hp):
        self.state, self.haz, self.hp = state, haz, hp

    def step(self, j, margin):                                   # margin: memory stream - remainder
        return self.state.step(self.haz[:, j], margin)            # -> P(other)

    def commit(self, i):
        self.state.commit(i)


class SideSwitcher:
    """Option A: the filter runs in the A / B frame (A = the voice the memory started with); a flag records whether
    the memory holds A. A commit only flips the flag; the posterior over (ear, side map) is unchanged."""

    def __init__(self, state, haz, ear, hp):
        self.state, self.haz, self.ear, self.hp = state, haz, ear, hp
        self.mem_is_a = np.ones(len(haz), bool)
        self.p_map = []

    def step(self, j, margin):
        m_a = np.where(self.mem_is_a, margin, -margin)           # margin of voice A against voice B
        p_a, p_map = self.state.step(self.haz[:, j], self.ear[:, j], m_a)
        self.p_map.append(p_map)
        return np.where(self.mem_is_a, 1 - p_a, p_a)             # P(other than the memory)

    def commit(self, i):
        self.mem_is_a[i] = ~self.mem_is_a[i]


def load_filter(run):
    sd = torch.load(C.CKPT_DIR / f"filter_{run}_{C.LOOP_EVIDENCE}.pt", map_location="cpu",
                    weights_only=False)["Stay/switch filter + EEG hazard"]
    with open(C.OUT_DIR / f"switch_oracle_{run}_{C.LOOP_EVIDENCE}.json") as f:
        hp = json.load(f)["Stay/switch filter + EEG hazard"]["params"]
    return {k: v.detach().cpu().numpy() for k, v in sd.items()}, hp


class LoopState:
    """Stay/switch filter state for a batch of listens (index 0 = the memory talker is attended)."""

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
        return self.p[:, 1].sum(-1)                              # P(other)

    def commit(self, i):
        self.p[i] = self.p[i, ::-1]


@torch.no_grad()
def run_loop(listens, store, gen, dac, norm, margin_fn, device, oracle=False, out=None):
    """-> s_c (B, N) conditional estimate at 16 kHz, w per 0.25 s step, memory per step, hp.
    c = DAC latents of the last 3 s of the output (refresh) or of the remainder (commit); mem_steps = the talker in
    memory per step (0 / 1, from the waveform correlation of the memory audio with the two clean talkers; scoring
    only). out (dict): receives "pools", the generator's pooled memory vector used for each 1 s block
    (B, n_blk, d), for the learned refiner (refine_stream)."""
    B = len(listens)
    n_all = int(C.TRIAL_SAMPLES / C.EEG_FS * C.SR)
    xs = np.stack([load_norm(l["mix_file"])[:, :n_all] for l in listens])
    mix = xs.sum(1)
    grid = listens[0]["times"].astype(float)
    t_start, win_n, blk_n, xf = 4.0, int(C.WIN_S * C.SR), C.SR, int(0.05 * C.SR)
    n_blk = int(round(60.0 - t_start))
    s_c = mix.copy()
    sw = margin_fn.make_switcher(listens)                        # side-blind filter, or Option A (SideSwitcher)
    hp = sw.hp
    g = torch.Generator(device=device).manual_seed(C.SEED)
    t0n = int(t_start * C.SR)
    mem_n = int(C.MG_MEM_S * C.SR)
    to_c = lambda wv: torch.from_numpy(np.ascontiguousarray(wv)).float().to(device)

    def mem_of(wv):                                              # (B, n) audio -> memory latents
        return norm(dac.encode(to_c(wv)))

    def side_of(i, wv, lo):                                      # which clean talker the memory audio is
        r = [abs(float(np.dot(wv, xs[i, k, lo:lo + len(wv)]))) / (np.linalg.norm(xs[i, k, lo:lo + len(wv)]) + 1e-8)
             for k in (0, 1)]
        return int(r[1] > r[0])

    c = mem_of(mix[:, t0n - mem_n:t0n])
    mem_wave, mem_lo = mix[:, t0n - mem_n:t0n].copy(), np.full(B, t0n - mem_n)
    if C.START == "random" and not oracle:                      # neutral start: a random one of the two talkers
        seg = torch.from_numpy(mix[:, :win_n]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, norm(dac.encode(seg)), c, 1.0, generator=g)
        y = dac.decode(norm.inverse(x.float()), win_n).cpu().numpy()
        streams = (y, mix[:, :win_n] - y)
        pick = np.array([zlib.crc32(f"{l['subject']}_t{l['trial']}".encode()) % 2 for l in listens])
        chosen = np.where(pick[:, None] == 0, streams[0], streams[1])
        s_c[:, :win_n] = chosen
        c = mem_of(chosen[:, win_n - mem_n:])
        mem_wave, mem_lo = chosen[:, win_n - mem_n:].copy(), np.full(B, win_n - mem_n)
    if not oracle:
        margin_fn.set_listens(store, listens)
    pause, last_commit = np.full(B, -1e9), np.full(B, -1e9)
    w_steps = np.ones((B, len(grid)))
    mem_steps = np.zeros((B, len(grid)), int)
    gi = 0
    pools = np.zeros((B, n_blk, C.HIDDEN), np.float32)
    for k in range(n_blk):
        t = t_start + k
        if oracle:
            sides = []
            for i, l in enumerate(listens):
                side = l["labels"][min(int(t * C.EEG_FS), C.TRIAL_SAMPLES - 1)]
                side = 0 if side < 0 else int(side)
                sides.append(side)
            lo = int(t * C.SR) - mem_n                           # the true talker's clean last 3 s
            c = mem_of(xs[np.arange(B), np.array(sides), lo:lo + mem_n])
        a0 = int((t + 1) * C.SR) - win_n
        seg = torch.from_numpy(mix[:, a0:a0 + win_n]).to(device)
        pools[:, k] = gen.pool(c).float().cpu().numpy()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, norm(dac.encode(seg)), c, 1.0, generator=g)
        y = dac.decode(norm.inverse(x.float()), win_n).cpu().numpy()
        b0 = int(t * C.SR)
        ramp = np.linspace(0, 1, xf)[None]
        s_c[:, b0 - xf:b0] = (1 - ramp) * s_c[:, b0 - xf:b0] + ramp * y[:, -blk_n - xf:-blk_n]
        s_c[:, b0:b0 + blk_n] = y[:, -blk_n:]
        if oracle:
            continue
        t1 = t + 1
        rem = mix - s_c
        hi = int(t1 * C.SR)
        a_emb, b_emb = mem_of(s_c[:, hi - mem_n:hi]), mem_of(rem[:, hi - mem_n:hi])
        steps = [j for j in range(gi, len(grid)) if grid[j] <= t1 + 1e-6]
        if steps:
            f0 = int((t1 - 4.0) * C.SR)
            mg = margin_fn(s_c[:, f0:hi], rem[:, f0:hi], t1, grid[steps])
            for si, j in enumerate(steps):
                gt = grid[j]
                p_other = sw.step(j, mg[:, si])
                for i in range(B):
                    if p_other[i] > hp["theta"] and gt - last_commit[i] >= hp["refractory_s"]:
                        sw.commit(i)
                        p_other[i] = 1 - p_other[i]
                        c[i], last_commit[i], pause[i] = b_emb[i], gt, gt + C.MEM_PAUSE_S
                        mem_wave[i], mem_lo[i] = rem[i, hi - mem_n:hi], hi - mem_n
                w_steps[:, j] = sw.weight(j, p_other) if hasattr(sw, "weight") else S.guidance(p_other, hp["gamma"])   # sage_switch_tse: soft gate
                mem_steps[:, j] = [side_of(i, mem_wave[i], mem_lo[i]) for i in range(B)]
            gi = steps[-1] + 1
        for i in range(B):
            if t1 >= pause[i]:                                   # the memory = the output's last 3 s
                c[i], mem_wave[i], mem_lo[i] = a_emb[i], s_c[i, hi - mem_n:hi], hi - mem_n
    if out is not None:
        out["pools"] = pools
    return s_c, w_steps, mem_steps, hp


@torch.no_grad()
def refine_stream(net, mix, s, pools, device, t_start=4.0):
    """The learned refiner over a closed-loop stream, block by block as the loop runs: for each 1 s block the 4 s
    window ending with it (mixture and stream), the pooled memory vector of that block; the block's last 1 s is kept,
    with the loop's 50 ms cross-fade. mix, s (B, N); pools (B, n_blk, d) -> refined stream (B, N)."""
    win_n, blk_n, xf = int(C.WIN_S * C.SR), C.SR, int(0.05 * C.SR)
    r = s.copy()
    ramp = np.linspace(0, 1, xf)[None]
    for k in range(pools.shape[1]):
        t = t_start + k
        a0, b0 = int((t + 1) * C.SR) - win_n, int(t * C.SR)
        y = net(torch.from_numpy(mix[:, a0:a0 + win_n]).float().to(device),
                torch.from_numpy(s[:, a0:a0 + win_n]).float().to(device),
                torch.from_numpy(pools[:, k]).float().to(device)).cpu().numpy()
        r[:, b0 - xf:b0] = (1 - ramp) * r[:, b0 - xf:b0] + ramp * y[:, -blk_n - xf:-blk_n]
        r[:, b0:b0 + blk_n] = y[:, -blk_n:]
    return r


def score_loop(listens, s_c, w_steps, oracle_s=None, s_pf=None, oracle_pf=None, s_rf=None, oracle_rf=None):
    rows = []
    for i, l in enumerate(listens):
        x8 = S.audio8k(l["mix_file"])
        sc8 = to8k(s_c[i])
        or8 = to8k(oracle_s[i]) if oracle_s is not None else None
        pf8 = to8k(s_pf[i]) if s_pf is not None else None
        opf8 = to8k(oracle_pf[i]) if oracle_pf is not None else None
        rf8 = to8k(s_rf[i]) if s_rf is not None else None
        orf8 = to8k(oracle_rf[i]) if oracle_rf is not None else None
        for a, b, side in S.segments_of(l):
            tt = np.arange(a, b) / C.METRIC_SR
            kk = np.clip(np.searchsorted(l["times"], tt, side="right") - 1, 0, w_steps.shape[1] - 1)
            w = w_steps[i, kk]
            xm, ref, oth = x8[0, a:b] + x8[1, a:b], x8[side, a:b], x8[1 - side, a:b]
            r = dict(listen=f"{l['subject']}_t{l['trial']}", side=side, dur=(b - a) / C.METRIC_SR, mean_w=float(w.mean()))
            r.update(score(xm, ref, None, "mix"))
            r.update(score(sc8[a:b], ref, oth, "hard"))
            r.update(score((1 - w) * xm + w * sc8[a:b], ref, None, "gated"))
            if or8 is not None:
                r.update(score(or8[a:b], ref, oth, "oracle"))
            if pf8 is not None:                                 # mask post-filter of the same streams
                r.update(score(pf8[a:b], ref, oth, "hard_pf"))
                r.update(score((1 - w) * xm + w * pf8[a:b], ref, None, "gated_pf"))
            if opf8 is not None:
                r.update(score(opf8[a:b], ref, oth, "oracle_pf"))
            if rf8 is not None:                                 # learned refiner of the same streams
                r.update(score(rf8[a:b], ref, oth, "hard_rf"))
                r.update(score((1 - w) * xm + w * rf8[a:b], ref, None, "gated_rf"))
            if orf8 is not None:
                r.update(score(orf8[a:b], ref, oth, "oracle_rf"))
            rows.append(r)
    return rows


def loop_table(res, rows, hp):
    names = {"hard": "closed loop, hard (w = 1)", "gated": "closed loop, gated",
             "oracle": "oracle memory (true labels)", "hard_pf": "closed loop, hard + post-filter",
             "gated_pf": "closed loop, gated + post-filter", "oracle_pf": "oracle memory + post-filter",
             "hard_rf": "closed loop, hard + learned refiner", "gated_rf": "closed loop, gated + learned refiner",
             "oracle_rf": "oracle memory + learned refiner"}
    dec, mx = res["decisions"], res["mixture"]
    levels = "loudness-normalised audio" if C.NORMALIZE else "original talker levels"
    lines = [f"## Closed loop on the test listens ({levels})", "",
             f"NODE_V2 copy, evidence `{res['evidence_run']}` (chosen on validation); start: {C.START}; theta "
             f"{hp['theta']}, refractory "
             f"{hp['refractory_s']} s, gamma {hp['gamma']}. Per true attention segment after 4 s ({len(rows)}); "
             f"mixture SI-SDR {mx['si_sdr']:.2f} dB, STOI {mx['stoi']:.3f}, PESQ {mx['pesq']:.2f}.", "",
             "| Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Correct talker |", "|---|---|---|---|---|---|"]
    for k, name in names.items():
        if k in res:
            v = res[k]
            acc = f"{100 * v['acc']:.1f} %" if "acc" in v else "–"
            lines.append(f"| {name} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | {v['pesq']:.2f} | {acc} |")
    lines += ["", f"Memory: accuracy {100 * dec['acc']:.1f} % (attend-left {100 * dec['acc_left']:.1f} %, attend-right "
                  f"{100 * dec['acc_right']:.1f} %), Sw-F1 {dec['sw_f1']:.3f}, switches / trial {dec['switches_per_trial']:.1f} "
                  f"(true {dec['true_per_trial']:.1f}), false / trial {dec['false_per_trial']:.1f}; mean guidance weight "
                  f"{res['mean_w']:.2f}."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=C.LOOP_BATCH, help="number of listens streamed in parallel")
    ap.add_argument("--no_oracle", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gen", default=C.RF_GEN, help="generator checkpoint in the checkpoint folder")
    ap.add_argument("--steps", type=int, default=C.RF_STEPS, help="Euler steps")
    ap.add_argument("--pf_power", type=float, default=C.PF_POWER, help="fixed post-filter: mask power")
    ap.add_argument("--refiner", action="store_true", help="also the learned refiner (refiner.py)")
    ap.add_argument("--switch", choices=["blind", "sidemap"], default="blind",
                    help="side-blind filter (default) or Option A, the side-aware 4-state filter (sidemap.py)")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    device = "cuda"
    C.N_STEPS = args.steps
    gen = load_generator(C.CKPT_DIR / args.gen, device=device)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.switch == "sidemap":                            # Option A: side-aware encoder, side map learned
        import sidemap
        run, margin_fn = C.SIDEMAP_TAG, SideMargin(device)
        listens = [l for l in sidemap.load() if l["split"] == "test"]
    else:
        run = loop_run()
        margin_fn = SwitchMargin(device, run)
        margin_fn.run = run
        listens = [l for l in S.load_evidence(S.load_listens(), run, C.LOOP_EVIDENCE) if l["split"] == "test"]
    print(f"closed-loop evidence: {run}", flush=True)
    store = margin_fn.store
    listens = listens[:args.max_listens]
    rows, sides, hp = [], [], None
    pf = lambda st, mx: postfilter(torch.from_numpy(st).float(), torch.from_numpy(mx).float(),
                                   args.pf_power).numpy().astype(np.float32)
    if args.refiner:
        from refiner import load_refiner
        rnet = load_refiner(device)
    for i in range(0, len(listens), args.batch_size):
        chunk = listens[i:i + args.batch_size]
        ext, oext = {}, {}
        s_c, w, mem, hp = run_loop(chunk, store, gen, dac, norm, margin_fn, device, out=ext)
        sides.extend(mem)
        o_s = None
        if not args.no_oracle:
            o_s = run_loop(chunk, store, gen, dac, norm, margin_fn, device, oracle=True, out=oext)[0]
        mx = np.stack([load_norm(l["mix_file"])[:, :s_c.shape[1]].sum(0) for l in chunk])
        s_pf = pf(s_c, mx)
        o_pf = pf(o_s, mx) if o_s is not None else None
        s_rf = refine_stream(rnet, mx, s_c, ext["pools"], device) if args.refiner else None
        o_rf = refine_stream(rnet, mx, o_s, oext["pools"], device) if args.refiner and o_s is not None else None
        rows.extend(score_loop(chunk, s_c, w, o_s, s_pf, o_pf, s_rf, o_rf))
        print(f"  {min(i + args.batch_size, len(listens))}/{len(listens)} listens", flush=True)
    keys = ["hard", "gated", "hard_pf", "gated_pf"] + ([] if args.no_oracle else ["oracle", "oracle_pf"])
    keys += (["hard_rf", "gated_rf"] + ([] if args.no_oracle else ["oracle_rf"])) if args.refiner else []
    res = summary(rows, keys)
    res.update(params=hp, decisions=S.decision_metrics(listens, sides), memory="dac", loudness_normalized=C.NORMALIZE,
               mean_w=float(np.mean([r["mean_w"] for r in rows])), start=C.START, evidence_run=run,
               steps=C.N_STEPS, pf_power=args.pf_power, generator=args.gen, batch_size=args.batch_size)
    text = loop_table(res, rows, hp)
    res["segments"] = rows
    stag = ("_sidemap" if args.switch == "sidemap" else "") + "_dacmem" + ("_refiner" if args.refiner else "")
    tag = args.tag or f"test_loop_{args.gen.replace('.pt', '')}{stag}" + (f"_n{args.max_listens}" if args.max_listens else "")
    with open(C.OUT_DIR / f"{tag}.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    (C.OUT_DIR / f"{tag}.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n-> {C.OUT_DIR / tag}.md / .json")


if __name__ == "__main__":
    main()
