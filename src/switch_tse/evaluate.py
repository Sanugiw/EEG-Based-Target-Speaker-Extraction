"""Evaluate the TSE module on the test split (8 kHz: SI-SDR, SI-SDRi, STOI, PESQ narrow-band).

    python evaluate.py --mode clean                    # generator with a correct memory
    python evaluate.py --mode loop                     # closed loop on whole test listens (default)
    python evaluate.py --mode loop --max_listens 4     # quick check

All audio is loudness-normalised (data.py): both talkers at the same active level, the mixture their sum.

clean  4 s windows every 2 s of the 8 test stimuli, both talkers as targets; the memory is the target talker's
       ECAPA embedding from a non-overlapping 3 s window of the same stimulus. Guidance weight w in W_GRID at
       N_STEPS Euler steps, and Euler steps in STEPS_GRID at w = 1. Accuracy = closer to the target than to the other.

loop   every test listen streamed in 1 s blocks from t = 4 s (the switching module's first decision):
         start:     C.START = "random": a probe extraction of [0, 4) s with the mixture's embedding gives one talker
                    (s) and the other (x - s); the memory starts as ONE OF THEM AT RANDOM (seeded per listen), so
                    loudness or voice type cannot pick the first talker. "mixture" (v1): the mixture's embedding.
         block:     sample the 4 s window [t - 3, t + 1) with the memory c (conditional estimate s_c, N_STEPS),
                    keep its newest second (50 ms cross-fade)
         feedback:  ECAPA of the last 3 s of s_c -> a(t), of x - s_c -> b(t); the trained switching module's
                    margin (NODE_V2 encoder + its Stage-1 speech tower and matcher) of s_c against x - s_c at each
                    0.25 s step, from the normalised Mel of the last 4 s
         filter:    the stay/switch filter, scalars refitted on validation (switch.py), one step every 0.25 s;
                    commit when P(other) > theta after the refractory time: c <- b(t), refresh paused 2 s;
                    otherwise c <- norm((1 - rho) c + rho a(t))
         output:    (1 - w) x + w s_c, w = max(0, 1 - 2 P(other)) ** gamma (gated) or 1 (hard). The feedback uses s_c.
       Also "oracle memory": the clean embedding of the truly attended talker (upper bound of the switching).
       Scored per true attention segment after 4 s against the attended talker. Memory accuracy: the memory is
       classified as the talker whose clean embedding is closest.
"""
import argparse
import json
import zlib

import numpy as np
import torch
from scipy.signal import resample_poly

import config as C
import switch as S
from data import Audio, ecapa_model, embed, load_ecapa, load_norm, mel128, mel_stats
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


# ================================================================ clean mode
@torch.no_grad()
def eval_clean(gen, dac, norm, device, max_stimuli=None, split="test"):
    audio, ecapa = Audio((split,)), load_ecapa()
    n = int(C.WIN_S * C.SR)
    crops = []
    for m in audio.split(split)[:max_stimuli]:
        x = audio.wav[m]
        starts = np.arange(ecapa[m].shape[1]) * C.ENR_HOP_S
        for s in np.arange(0, x.shape[1] / C.SR - C.WIN_S + 1e-6, 2.0):
            ok = np.flatnonzero((starts + C.ENR_WIN_S <= s) | (starts >= s + C.WIN_S))
            k = ok[np.argmin(np.abs(starts[ok] + C.ENR_WIN_S / 2 - (s + C.WIN_S / 2)))]
            a = int(s * C.SR)
            for tgt in (0, 1):
                crops.append((x[0, a:a + n] + x[1, a:a + n], x[tgt, a:a + n], x[1 - tgt, a:a + n], ecapa[m][tgt, k]))
    settings = [(w, C.N_STEPS) for w in C.W_GRID] + [(1.0, st) for st in C.STEPS_GRID if st != C.N_STEPS]
    res, g = {}, torch.Generator(device=device)
    for w, steps in settings:
        g.manual_seed(C.SEED)
        rows = []
        for i in range(0, len(crops), C.EVAL_BATCH):
            mix, tgt, oth, c = (torch.from_numpy(np.stack([cr[j] for cr in crops[i:i + C.EVAL_BATCH]])).to(device)
                                for j in range(4))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = sample(gen, norm(dac.encode(mix)), c, w, steps=steps, generator=g)
            yt = dac.decode(norm.inverse(x.float()), n)
            outs = {"gen": yt.cpu().numpy()}
            for p in C.PF_POWERS:                               # mask post-filter of the same samples
                outs[f"pf{p:g}"] = postfilter(yt.float(), mix.float(), p).cpu().numpy()
            for k in range(len(yt)):
                t8, o8, m8 = (to8k(v[k].cpu().numpy()) for v in (tgt, oth, mix))
                r = score(m8, t8, None, "mix")
                for name, y in outs.items():
                    r.update(score(to8k(y[k]), t8, o8, name))
                rows.append(r)
        s = summary(rows, list(outs))
        for name in outs:
            pf = "none" if name == "gen" else name[2:]
            res[f"w={w:g}, steps={steps}, pf={pf}"] = dict(s[name], n=s["n"], mixture=s["mixture"])
            print(f"  w {w:g}, {steps} steps, post-filter {pf}: SI-SDR {s[name]['si_sdr']:+.2f} dB (i "
                  f"{s[name]['si_sdri']:+.2f})  STOI {s[name]['stoi']:.3f}  PESQ {s[name]['pesq']:.2f}  accuracy "
                  f"{100 * s[name]['acc']:.1f} %", flush=True)
    mixs = next(iter(res.values()))["mixture"]
    lines = [f"## Generator with a correct memory ({split} stimuli, 4 s windows every 2 s, both talkers, normalised "
             "audio)", "", f"Mixture: SI-SDR {mixs['si_sdr']:+.2f} dB, STOI {mixs['stoi']:.3f}, PESQ {mixs['pesq']:.2f}. "
             "Post-filter: mask from the output and the remainder applied to the mixture (power 1 or 2).", "",
             "| Guidance w | Euler steps | Post-filter | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        w, st, pf = k.split(", ")
        lines.append(f"| {w[2:]} | {st[6:]} | {pf[3:]} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | "
                     f"{v['pesq']:.2f} | {100 * v['acc']:.1f} % |")
    return res, "\n".join(lines)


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
def run_loop(listens, store, gen, dac, norm, ecapa_net, margin_fn, device, oracle=False, memory="ecapa", out=None):
    """-> s_c (B, N) conditional estimate at 16 kHz, w per 0.25 s step, memory per step, hp.
    memory "ecapa": c = ECAPA embedding (mem_steps = embedding per step). "dac" (Option 1, memgen.py): c = DAC latents
    of the last 3 s of the output (refresh) or of the remainder (commit); mem_steps = the talker in memory per step
    (0 / 1, from the waveform correlation of the memory audio with the two clean talkers; scoring only).
    out (dict, DAC memory): receives "pools", the generator's pooled memory vector used for each 1 s block (B, n_blk, d),
    for the learned refiner (refine_stream)."""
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
    ecapa = None if memory == "dac" else load_ecapa()
    g = torch.Generator(device=device).manual_seed(C.SEED)
    t0n = int(t_start * C.SR)
    dacmem = memory == "dac"
    mem_n = int(C.MG_MEM_S * C.SR)
    to_c = lambda wv: torch.from_numpy(np.ascontiguousarray(wv)).float().to(device)

    def mem_of(wv):                                              # (B, n) audio -> memory
        return norm(dac.encode(to_c(wv))) if dacmem else embed(ecapa_net, to_c(wv)).cpu().numpy()

    def side_of(i, wv, lo):                                      # which clean talker the memory audio is
        r = [abs(float(np.dot(wv, xs[i, k, lo:lo + len(wv)]))) / (np.linalg.norm(xs[i, k, lo:lo + len(wv)]) + 1e-8)
             for k in (0, 1)]
        return int(r[1] > r[0])

    c = mem_of(mix[:, t0n - 3 * C.SR:t0n])
    mem_wave, mem_lo = mix[:, t0n - mem_n:t0n].copy(), np.full(B, t0n - mem_n)
    if C.START == "random" and not oracle:                      # neutral start: a random one of the two talkers
        seg = torch.from_numpy(mix[:, :win_n]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, norm(dac.encode(seg)), c if dacmem else to_c(c), 1.0, generator=g)
        y = dac.decode(norm.inverse(x.float()), win_n).cpu().numpy()
        streams = (y, mix[:, :win_n] - y)
        pick = np.array([zlib.crc32(f"{l['subject']}_t{l['trial']}".encode()) % 2 for l in listens])
        chosen = np.where(pick[:, None] == 0, streams[0], streams[1])
        s_c[:, :win_n] = chosen
        c = mem_of(chosen[:, win_n - 3 * C.SR:])
        mem_wave, mem_lo = chosen[:, win_n - mem_n:].copy(), np.full(B, win_n - mem_n)
    if not oracle:
        margin_fn.set_listens(store, listens)
    pause, last_commit = np.full(B, -1e9), np.full(B, -1e9)
    w_steps = np.ones((B, len(grid)))
    mem_steps = np.zeros((B, len(grid)), int) if dacmem else np.zeros((B, len(grid), 192))
    gi = 0
    pools = np.zeros((B, n_blk, C.HIDDEN), np.float32) if dacmem else None
    for k in range(n_blk):
        t = t_start + k
        if oracle:
            sides = []
            for i, l in enumerate(listens):
                side = l["labels"][min(int(t * C.EEG_FS), C.TRIAL_SAMPLES - 1)]
                side = 0 if side < 0 else int(side)
                sides.append(side)
                if not dacmem:
                    kk = max(0, min(int((t - C.ENR_WIN_S) / C.ENR_HOP_S), ecapa[l["mix_file"]].shape[1] - 1))
                    c[i] = ecapa[l["mix_file"]][side, kk]
            if dacmem:                                           # the true talker's clean last 3 s
                lo = int(t * C.SR) - mem_n
                c = mem_of(xs[np.arange(B), np.array(sides), lo:lo + mem_n])
        a0 = int((t + 1) * C.SR) - win_n
        seg = torch.from_numpy(mix[:, a0:a0 + win_n]).to(device)
        if dacmem:
            pools[:, k] = gen.pool(c).float().cpu().numpy()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = sample(gen, norm(dac.encode(seg)), c if dacmem else to_c(c), 1.0, generator=g)
        y = dac.decode(norm.inverse(x.float()), win_n).cpu().numpy()
        b0 = int(t * C.SR)
        ramp = np.linspace(0, 1, xf)[None]
        s_c[:, b0 - xf:b0] = (1 - ramp) * s_c[:, b0 - xf:b0] + ramp * y[:, -blk_n - xf:-blk_n]
        s_c[:, b0:b0 + blk_n] = y[:, -blk_n:]
        if oracle:
            continue
        t1 = t + 1
        rem = mix - s_c
        lo, hi = int((t1 - C.ENR_WIN_S) * C.SR), int(t1 * C.SR)
        if dacmem:
            a_emb, b_emb = mem_of(s_c[:, hi - mem_n:hi]), mem_of(rem[:, hi - mem_n:hi])
        else:
            emb = mem_of(np.concatenate([s_c[:, lo:hi], rem[:, lo:hi]]))
            a_emb, b_emb = emb[:B], emb[B:]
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
                w_steps[:, j] = S.guidance(p_other, hp["gamma"])
                mem_steps[:, j] = [side_of(i, mem_wave[i], mem_lo[i]) for i in range(B)] if dacmem else c
            gi = steps[-1] + 1
        for i in range(B):
            if t1 >= pause[i]:
                if dacmem:                                       # the memory = the output's last 3 s
                    c[i], mem_wave[i], mem_lo[i] = a_emb[i], s_c[i, hi - mem_n:hi], hi - mem_n
                else:
                    v = (1 - C.MEM_RHO) * c[i] + C.MEM_RHO * a_emb[i]
                    c[i] = v / (np.linalg.norm(v) + 1e-8)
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


def memory_sides(listens, mem_steps):
    ecapa, out = load_ecapa(), []
    for i, l in enumerate(listens):
        e = ecapa[l["mix_file"]]
        kk = np.clip(((l["times"] - C.ENR_WIN_S / 2) / C.ENR_HOP_S).astype(int), 0, e.shape[1] - 1)
        out.append((np.einsum("td,td->t", mem_steps[i], e[1, kk]) > np.einsum("td,td->t", mem_steps[i], e[0, kk]))
                   .astype(int))
    return out


def loop_table(res, rows, hp):
    names = {"hard": "closed loop, hard (w = 1)", "gated": "closed loop, gated",
             "oracle": "oracle memory (true labels)", "hard_pf": "closed loop, hard + post-filter",
             "gated_pf": "closed loop, gated + post-filter", "oracle_pf": "oracle memory + post-filter",
             "hard_rf": "closed loop, hard + learned refiner", "gated_rf": "closed loop, gated + learned refiner",
             "oracle_rf": "oracle memory + learned refiner"}
    dec, mx = res["decisions"], res["mixture"]
    lines = ["## Closed loop on the test listens (switching module inside the TSE block, normalised audio)", "",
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
    ap.add_argument("--mode", choices=["clean", "loop"], default="loop")
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--max_stimuli", type=int, default=None)
    ap.add_argument("--no_oracle", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gen", default="best.pt", help="generator checkpoint in the checkpoint folder (refine_best.pt)")
    ap.add_argument("--split", choices=["val", "test"], default="test", help="clean mode only")
    ap.add_argument("--steps", type=int, default=None, help="Euler steps (default C.N_STEPS)")
    ap.add_argument("--pf_power", type=float, default=C.PF_POWERS[-1], help="loop: post-filter power")
    ap.add_argument("--refiner", action="store_true", help="loop, DAC memory: also the learned refiner (refiner.py)")
    ap.add_argument("--memory", choices=["ecapa", "dac"], default="ecapa",
                    help="loop: talker memory = ECAPA embedding (default) or DAC latents (Option 1, memgen.py)")
    ap.add_argument("--switch", choices=["blind", "sidemap"], default="blind",
                    help="loop: side-blind filter (default) or Option A, the side-aware 4-state filter (sidemap.py)")
    args = ap.parse_args()
    device = "cuda"
    if args.steps:
        C.N_STEPS = args.steps
    if args.memory == "dac":
        from memgen import load_memgen
        gen = load_memgen(C.CKPT_DIR / args.gen, device=device)
    else:
        gen = load_generator(C.CKPT_DIR / args.gen, device=device)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    gtag = "" if args.gen == "best.pt" else "_" + args.gen.replace(".pt", "")
    if args.mode == "clean":
        res, text = eval_clean(gen, dac, norm, device, args.max_stimuli, args.split)
    else:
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
        net_ecapa, store = (None if args.memory == "dac" else ecapa_model(device)), margin_fn.store
        listens = listens[:args.max_listens]
        s_all, w_all, m_all, o_all, hp = [], [], [], [], None
        rf_all, orf_all = [], []
        if args.refiner:
            from refiner import load_refiner
            rnet = load_refiner(device)
        for i in range(0, len(listens), C.LOOP_BATCH):
            chunk = listens[i:i + C.LOOP_BATCH]
            ext, oext = {}, {}
            s_c, w, mem, hp = run_loop(chunk, store, gen, dac, norm, net_ecapa, margin_fn, device, memory=args.memory,
                                       out=ext)
            s_all.append(s_c); w_all.append(w); m_all.append(mem)
            if not args.no_oracle:
                o_all.append(run_loop(chunk, store, gen, dac, norm, net_ecapa, margin_fn, device, oracle=True,
                                      memory=args.memory, out=oext)[0])
            if args.refiner:
                mx = np.stack([load_norm(l["mix_file"])[:, :s_c.shape[1]].sum(0) for l in chunk])
                rf_all.append(refine_stream(rnet, mx, s_c, ext["pools"], device))
                if not args.no_oracle:
                    orf_all.append(refine_stream(rnet, mx, o_all[-1], oext["pools"], device))
            print(f"  {min(i + C.LOOP_BATCH, len(listens))}/{len(listens)} listens", flush=True)
        w = np.concatenate(w_all)
        s_c = np.concatenate(s_all)
        o_s = np.concatenate(o_all) if o_all else None
        mixes = np.stack([load_norm(l["mix_file"])[:, :s_c.shape[1]].sum(0) for l in listens])
        pf = lambda st: postfilter(torch.from_numpy(st).float(), torch.from_numpy(mixes).float(), args.pf_power).numpy()
        s_rf = np.concatenate(rf_all) if rf_all else None
        o_rf = np.concatenate(orf_all) if orf_all else None
        rows = score_loop(listens, s_c, w, o_s, pf(s_c), pf(o_s) if o_s is not None else None, s_rf, o_rf)
        keys = ["hard", "gated", "hard_pf", "gated_pf"] + ([] if args.no_oracle else ["oracle", "oracle_pf"])
        keys += (["hard_rf", "gated_rf"] + ([] if args.no_oracle else ["oracle_rf"])) if args.refiner else []
        res = summary(rows, keys)
        sides = list(np.concatenate(m_all)) if args.memory == "dac" else memory_sides(listens, np.concatenate(m_all))
        res.update(params=hp, decisions=S.decision_metrics(listens, sides), memory=args.memory,
                   mean_w=float(np.mean([r["mean_w"] for r in rows])), start=C.START, evidence_run=run,
                   steps=C.N_STEPS, pf_power=args.pf_power, generator=args.gen)
        text = loop_table(res, rows, hp)
        res["segments"] = rows
    split = args.split if args.mode == "clean" else "test"
    stag = "_sidemap" if args.mode == "loop" and args.switch == "sidemap" else ""
    stag += "_dacmem" if args.mode == "loop" and args.memory == "dac" else ""
    stag += "_refiner" if args.mode == "loop" and args.refiner else ""
    tag = args.tag or f"{split}_{args.mode}{gtag}{stag}" + (f"_n{args.max_listens}" if args.max_listens else "")
    with open(C.OUT_DIR / f"{tag}.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    (C.OUT_DIR / f"{tag}.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n-> {C.OUT_DIR / tag}.md / .json")


if __name__ == "__main__":
    main()
