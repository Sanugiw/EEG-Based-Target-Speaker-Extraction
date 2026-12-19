"""Evaluation on the test split: SI-SDR, SI-SDRi, STOI (8 kHz; PESQ narrow-band in clean mode). Design section 8.

    python evaluate.py --mode clean       # OP1: correct memory for both voices
    python evaluate.py --mode loop        # OP2 + OP3: self-made memory in the 1 s loop, then EEG decisions
    python evaluate.py --mode all
    python evaluate.py --mode loop --max_stimuli 2 --max_listens 8      # quick check

All audio is loudness-normalised (both talkers at the same active level, the mixture their sum).

clean (OP1)  4 s windows every 2 s of the 8 test stimuli (switch_tse's test_clean windows). Lane A = left talker,
             lane B = right talker; each lane's memory = the talker's photo from the nearest non-overlapping 3 s window
             + 8 s of its clean latents just before the window (after, at the start). Outputs: generator (decoded),
             fixed two-voice mask, cleaner. Also "photo only" (no bank) and 16 steps. Scored per voice;
             correct = closer to its own talker than to the other.
loop         acoustic part, once per test stimulus (the voices never depend on the EEG): 0-4 s bootstrap (pretrained
             SepFormer -> photos + banks), the first 4 s window generated, then 1 s blocks: the window [t - 3, t + 1)
             -> both voices -> cleaner -> name check (swap A / B if the new photos match the other memory) -> newest
             second written with a 50 ms cross-fade -> memory update when the two new photos are distinct (photo
             e <- norm(0.8 e + 0.2 a), bank += the newest 50 frames, first in first out, 8 s); bootstrap again if
             the two photos collapse. Then every test listen (144):
               OP3  NODE_V2 margin of voice A vs B every 0.25 s from the last 2 s -> stay/switch filter (switch_tse,
                    fitted on validation) -> commit / played voice; output hard (played voice) or gated
                    (w x played + (1 - w) x mixture, w = max(0, 1 - 2 P(other))^gamma). Start voice random per listen.
               OP2  true attention: the voice slot that holds the attended talker (one slot-to-talker map per
                    stimulus, from the whole trial), i.e. the system with perfect attention decoding.
               shuffled EEG control: the EEG and hazard of another test listen of the same subject (other stimulus).
             Scored per true attention segment after the first decision (>= 1 s) against the attended talker.
"""
import argparse
import json
import zlib

import numpy as np
import torch
from scipy.signal import resample_poly

import brain as Bn
import config as C
from data import Audio, _photo_index, bank_start, ecapa_model, embed, load_ecapa, load_latents, load_norm
from model import FrozenDAC, LatentNorm, load_cleaner, load_generator, postfilter2, sample

EVAL_BATCH = 12


# ================================================================ metrics
def to8k(x):
    return resample_poly(x, C.METRIC_SR, C.SR, axis=-1).astype(np.float32)


def sdr8(est, ref):
    e, r = est - est.mean(), ref - ref.mean()
    proj = (e @ r) / (r @ r + 1e-8) * r
    return float(10 * np.log10((proj @ proj + 1e-8) / ((e - proj) @ (e - proj) + 1e-8)))


def score(est, ref, other, prefix, pesq_on=False):
    from pystoi import stoi
    r = {f"{prefix}_si_sdr": sdr8(est, ref), f"{prefix}_stoi": float(stoi(ref, est, C.METRIC_SR))}
    if pesq_on:
        from pesq import pesq
        try:
            r[f"{prefix}_pesq"] = float(pesq(C.METRIC_SR, ref, est, "nb"))
        except Exception:
            r[f"{prefix}_pesq"] = float("nan")
    if other is not None:
        r[f"{prefix}_other"] = sdr8(est, other)
    return r


def summary(rows, keys):
    cap = C.SI_SDR_CAP
    mix = np.clip([r["mix_si_sdr"] for r in rows], -cap, cap)
    out = dict(n=len(rows), mixture=dict(si_sdr=float(mix.mean()), stoi=float(np.mean([r["mix_stoi"] for r in rows]))))
    if "mix_pesq" in rows[0]:
        out["mixture"]["pesq"] = float(np.nanmean([r["mix_pesq"] for r in rows]))
    for k in keys:
        v = np.clip([r[f"{k}_si_sdr"] for r in rows], -cap, cap)
        out[k] = dict(si_sdr=float(v.mean()), si_sdri=float((v - mix).mean()),
                      stoi=float(np.mean([r[f"{k}_stoi"] for r in rows])))
        if f"{k}_pesq" in rows[0]:
            out[k]["pesq"] = float(np.nanmean([r[f"{k}_pesq"] for r in rows]))
        if f"{k}_other" in rows[0]:
            out[k]["acc"] = float(np.mean([r[f"{k}_si_sdr"] > r[f"{k}_other"] for r in rows]))
    return out


def encode(dac, norm, wav, chunk=12):
    return torch.cat([norm(dac.encode(wav[i:i + chunk])) for i in range(0, len(wav), chunk)])


@torch.no_grad()
def generate(gen, dac, norm, mix, c, bank, blen, steps, g):
    """mix (B, N) -> latents (B, 2, T, D), decoded voices (B, 2, N)."""
    B = mix.shape[0]
    z_mix = encode(dac, norm, mix)
    has_c = torch.ones(B, dtype=torch.bool, device=mix.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = sample(gen, z_mix, c, has_c, bank, blen, steps, g)
    _, _, T, D = x.shape
    return x, dac.decode(norm.inverse(x.reshape(2 * B, T, D)), mix.shape[-1]).view(B, 2, -1)


# ================================================================ OP1: correct memory
@torch.no_grad()
def eval_clean(gen, cleaner, dac, norm, device, max_stimuli=None, pesq_on=True, max_windows=None):
    audio, ecapa = Audio(("test",)), load_ecapa()
    mixes = audio.split("test")[:max_stimuli]
    lat = load_latents(mixes)
    items = [(m, int(s * C.SR)) for m in mixes
             for s in np.arange(0, audio.wav[m].shape[1] / C.SR - C.WIN_S + 1e-6, 2.0)][:max_windows]
    settings = [("8 steps, photo + bank", 8, True), ("8 steps, photo only", 8, False), ("16 steps, photo + bank", 16, True)]
    res, lines_cfg = {}, []
    for name, steps, use_bank in settings:
        g = torch.Generator(device=device).manual_seed(C.SEED)
        rows = []
        for i in range(0, len(items), EVAL_BATCH):
            chunk = items[i:i + EVAL_BATCH]
            tgt = np.stack([audio.wav[m][:, a:a + C.WIN_N] for m, a in chunk])           # (B, 2, N)
            c = np.stack([[ecapa[m][k][_photo_index(np.arange(ecapa[m].shape[1]) * C.ENR_HOP_S * C.SR, a, C.WIN_N,
                                                    None)] for k in range(2)] for m, a in chunk])
            bank = np.zeros((len(chunk), 2, C.BANK_F, C.LATENT_DIM), np.float32)
            blen = np.zeros((len(chunk), 2), np.int64)
            if use_bank:
                for j, (m, a) in enumerate(chunk):
                    z = lat[m]
                    b0 = bank_start(z.shape[1], a // C.HOP, C.BANK_F, None)
                    bank[j] = z[:, b0:b0 + C.BANK_F]
                    blen[j] = C.BANK_F
            T_ = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(device)
            mix = T_(tgt.sum(1).astype(np.float32))
            _, y = generate(gen, dac, norm, mix, T_(c.astype(np.float32)), T_(bank), T_(blen), steps, g)
            outs = {"generator": y, "fixed_mask": torch.stack(postfilter2(mix, y[:, 0], y[:, 1], 1.0), 1),
                    "cleaner": torch.stack(cleaner(mix, y[:, 0], y[:, 1]), 1)}
            outs = {k: v.float().cpu().numpy() for k, v in outs.items()}
            m8 = to8k(mix.cpu().numpy())
            t8 = to8k(tgt)
            for j in range(len(chunk)):
                for k in range(2):
                    r = score(m8[j], t8[j, k], None, "mix", pesq_on)
                    for o, y_ in outs.items():
                        r.update(score(to8k(y_[j, k]), t8[j, k], t8[j, 1 - k], o, pesq_on))
                    rows.append(r)
        s = summary(rows, list(outs))
        res[name] = s
        for o in outs:
            v = s[o]
            print(f"RESULT clean | {name} | {o}: SI-SDR {v['si_sdr']:+.2f} dB (SI-SDRi {v['si_sdri']:+.2f})  STOI "
                  f"{v['stoi']:.3f}" + (f"  PESQ {v['pesq']:.2f}" if "pesq" in v else "") +
                  f"  correct {100 * v['acc']:.1f}%", flush=True)
    mx = next(iter(res.values()))["mixture"]
    lines = ["## OP1: generator with a correct memory (test stimuli, 4 s windows every 2 s, both voices, 8 kHz)", "",
             f"{next(iter(res.values()))['n']} voice windows. Mixture: SI-SDR {mx['si_sdr']:+.2f} dB, STOI {mx['stoi']:.3f}"
             + (f", PESQ {mx['pesq']:.2f}" if "pesq" in mx else "") + ". switch_tse v2 refine on the same windows: "
             "+3.14 dB SI-SDRi raw, +7.05 dB with its post-filter, STOI 0.746 / 0.793.", "",
             "| Setting | Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | PESQ | Correct voice |", "|---|---|---|---|---|---|---|"]
    for name, s in res.items():
        for o in ("generator", "fixed_mask", "cleaner"):
            v = s[o]
            lines.append(f"| {name} | {o.replace('_', ' ')} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | "
                         f"{v.get('pesq', float('nan')):.2f} | {100 * v['acc']:.1f} % |")
    return res, "\n".join(lines)


# ================================================================ acoustic loop (once per stimulus)
class Acoustic:
    def __init__(self, gen, cleaner, dac, norm, device):
        from speechbrain.inference.separation import SepformerSeparation
        self.gen, self.cleaner, self.dac, self.norm, self.device = gen, cleaner, dac, norm, device
        self.ecapa = ecapa_model(device)
        self.sep = SepformerSeparation.from_hparams(source=C.SEPARATOR, savedir=str(C.CKPT_DIR / "sepformer"),
                                                    run_opts={"device": device})
        self.g = torch.Generator(device=device).manual_seed(C.SEED)

    def photos(self, v):                                          # (n, 2, N) -> (n, 2, 192) from the last 3 s
        n = v.shape[0]
        return embed(self.ecapa, v[..., -int(C.ENR_WIN_S * C.SR):].reshape(2 * n, -1).float()).view(n, 2, -1)

    @torch.no_grad()
    def bootstrap(self, seg):
        """seg (n, N) -> separator voices (n, 2, N) -> photos, banks (4 s of latents)."""
        est = self.sep.separate_batch(seg.float()).permute(0, 2, 1)
        est = torch.nn.functional.pad(est, (0, max(0, seg.shape[-1] - est.shape[-1])))[..., :seg.shape[-1]]
        n = seg.shape[0]
        z = encode(self.dac, self.norm, est.reshape(2 * n, -1)).view(n, 2, -1, C.LATENT_DIM)
        return self.photos(est), z

    def window(self, seg):
        x, y = generate(self.gen, self.dac, self.norm, seg, self.e, self.bank, self.blen, C.N_STEPS, self.g)
        yc = torch.stack(self.cleaner(seg, y[:, 0], y[:, 1]), 1)
        return y, yc

    def push(self, i, z_new):
        """Append the newest frames (2, F, D) to the banks of item i (first in, first out)."""
        for k in range(2):
            L = int(self.blen[i, k])
            v = torch.cat([self.bank[i, k, :L], z_new[k]])[-C.BANK_F:]
            self.bank[i, k, :len(v)] = v
            self.blen[i, k] = len(v)

    def reset(self, idx, seg):
        e, z = self.bootstrap(seg[idx])
        for j, i in enumerate(idx):
            self.e[i] = e[j]
            self.bank[i] = 0
            self.bank[i, :, :z.shape[2]] = z[j]
            self.blen[i] = z.shape[2]

    @torch.no_grad()
    def run(self, mix, max_blocks=None):
        """mix (B, N) normalised mixtures -> {"gen", "clean"}: (B, 2, N) voices, stats. max_blocks: smoke tests."""
        dev, B, N = self.device, mix.shape[0], mix.shape[1]
        mt = torch.from_numpy(mix).to(dev)
        W, blk, xf = C.WIN_N, C.SR, int(C.XFADE_S * C.SR)
        self.e = torch.zeros(B, 2, C.EMB_DIM, device=dev)
        self.bank = torch.zeros(B, 2, C.BANK_F, C.LATENT_DIM, device=dev)
        self.blen = torch.zeros(B, 2, dtype=torch.long, device=dev)
        self.reset(list(range(B)), mt[:, :W])
        out = {k: torch.zeros(B, 2, N, device=dev) for k in ("gen", "clean")}
        y, yc = self.window(mt[:, :W])
        stats = dict(swaps=0, rebootstraps=0, updates=0, blocks=0)
        collapse = np.zeros(B, int)
        n_blk = min(int(N / C.SR - C.T_START), max_blocks or 10 ** 9)
        for k in range(-1, n_blk):
            if k >= 0:
                t = int(C.T_START) + k
                a0 = (t + 1) * C.SR - W
                seg = mt[:, a0:a0 + W]
                y, yc = self.window(seg)
            else:
                seg = mt[:, :W]
            a = self.photos(yc)
            same = (a * self.e).sum(-1).sum(-1)
            cross = (a[:, 0] * self.e[:, 1]).sum(-1) + (a[:, 1] * self.e[:, 0]).sum(-1)
            swap = cross > same
            if swap.any():
                y[swap], yc[swap], a[swap] = y[swap].flip(1), yc[swap].flip(1), a[swap].flip(1)
                stats["swaps"] += int(swap.sum())
            if k < 0:                                            # the first window, after the name check
                out["gen"][..., :W], out["clean"][..., :W] = y, yc
            else:
                b0 = t * C.SR
                ramp = torch.linspace(0, 1, xf, device=dev)
                for key, v in (("gen", y), ("clean", yc)):
                    o = out[key]
                    o[..., b0 - xf:b0] = (1 - ramp) * o[..., b0 - xf:b0] + ramp * v[..., -blk - xf:-blk]
                    o[..., b0:b0 + blk] = v[..., -blk:]
                stats["blocks"] += B
            distinct = (a[:, 0] * a[:, 1]).sum(-1) < C.MEM_DISTINCT
            if distinct.any():
                zc = encode(self.dac, self.norm, yc.reshape(2 * B, W)).view(B, 2, -1, C.LATENT_DIM)
                for i in torch.nonzero(distinct).flatten().tolist():
                    v = (1 - C.MEM_RHO) * self.e[i] + C.MEM_RHO * a[i]
                    self.e[i] = torch.nn.functional.normalize(v, dim=-1)
                    self.push(i, zc[i, :, -C.CODEC_RATE:] if k >= 0 else zc[i])
                stats["updates"] += int(distinct.sum())
            cos_e = (self.e[:, 0] * self.e[:, 1]).sum(-1).cpu().numpy()
            collapse = np.where(cos_e > C.COLLAPSE_COS, collapse + 1, 0)
            bad = np.flatnonzero(collapse >= C.COLLAPSE_BLOCKS).tolist()
            if bad:
                self.reset(bad, seg)
                collapse[bad] = 0
                stats["rebootstraps"] += len(bad)
        return {k: v.cpu().numpy() for k, v in out.items()}, stats


# ================================================================ brain part (per listen)
@torch.no_grad()
def brain_loop(listens, voices, margin, fp, hp, eeg_from=None):
    """voices: {mix_file: (2, N) cleaned voices}. -> played slot (B, G) (0 = A), guidance w (B, G)."""
    B = len(listens)
    grid = listens[0]["times"].astype(float)
    G = len(grid)
    haz = np.stack([l["haz"] for l in (eeg_from or listens)])
    margin.set_listens(listens, eeg_from)
    S = np.stack([voices[l["mix_file"]] for l in listens])
    state = Bn.LoopState(B, fp)
    played = np.array([zlib.crc32(f"{l['subject']}_t{l['trial']}".encode()) % 2 for l in listens])
    last = np.full(B, -1e9)
    w_steps, p_steps = np.ones((B, G)), np.zeros((B, G), int)
    gi = 0
    for t1 in range(int(C.T_START) + 1, int(S.shape[-1] / C.SR) + 1):
        steps = [j for j in range(gi, G) if grid[j] <= t1 + 1e-6]
        if not steps:
            continue
        f0, f1 = (t1 - 4) * C.SR, t1 * C.SR
        mg = margin(S[:, 0, f0:f1], S[:, 1, f0:f1], t1, grid[steps])          # A - B
        for si, j in enumerate(steps):
            p_other = state.step(haz[:, j], np.where(played == 0, mg[:, si], -mg[:, si]))
            for i in range(B):
                if p_other[i] > hp["theta"] and grid[j] - last[i] >= hp["refractory_s"]:
                    state.commit(i)
                    p_other[i] = 1 - p_other[i]
                    played[i] ^= 1
                    last[i] = grid[j]
            w_steps[:, j] = Bn.guidance(p_other, hp["gamma"])
            p_steps[:, j] = played
        gi = steps[-1] + 1
    return p_steps, w_steps


def slot_map(voices, mix_file):
    """slot -> talker (0 left / 1 right) for a stimulus from the whole trial after T_START; and block consistency."""
    x8 = Bn.audio8k(mix_file)
    v8 = to8k(voices)
    a = int(C.T_START * C.METRIC_SR)
    n = min(x8.shape[1], v8.shape[1])
    keep = sdr8(v8[0, a:n], x8[0, a:n]) + sdr8(v8[1, a:n], x8[1, a:n])
    flip = sdr8(v8[0, a:n], x8[1, a:n]) + sdr8(v8[1, a:n], x8[0, a:n])
    m = np.array([0, 1]) if keep >= flip else np.array([1, 0])
    blocks = []
    for s in range(a, n - C.METRIC_SR + 1, C.METRIC_SR):
        e = slice(s, s + C.METRIC_SR)
        blocks.append((sdr8(v8[0, e], x8[m[0], e]) + sdr8(v8[1, e], x8[m[1], e])) >=
                      (sdr8(v8[0, e], x8[1 - m[0], e]) + sdr8(v8[1, e], x8[1 - m[1], e])))
    return m, float(np.mean(blocks))


def render(x8, v8, slot_per_sample, w_per_sample, mix8):
    hard = np.where(slot_per_sample == 0, v8[0], v8[1])
    return hard, w_per_sample * hard + (1 - w_per_sample) * mix8


def score_listens(listens, voices8, maps, decisions, outputs):
    """decisions: {name: (played (B, G), w (B, G))}; outputs: [(row name, decision name or "true", stream key, gated)]."""
    rows = []
    for i, l in enumerate(listens):
        x8 = Bn.audio8k(l["mix_file"])
        grid = l["times"]
        for a, b, side in Bn.segments_of(l):
            xm, ref, oth = x8[0, a:b] + x8[1, a:b], x8[side, a:b], x8[1 - side, a:b]
            kk = np.clip(np.searchsorted(grid, np.arange(a, b) / C.METRIC_SR, side="right") - 1, 0, len(grid) - 1)
            r = dict(listen=f"{l['subject']}_t{l['trial']}", side=side, dur=(b - a) / C.METRIC_SR)
            r.update(score(xm, ref, None, "mix"))
            for name, dec, key, gated in outputs:
                v8 = voices8[key][l["mix_file"]][:, a:b]
                if dec == "true":                                    # the slot that holds the attended talker
                    slot = np.full(b - a, int(np.flatnonzero(maps[l["mix_file"]] == side)[0]))
                    w = np.ones(b - a)
                else:
                    played, ws = decisions[dec]
                    slot, w = played[i, kk], (ws[i, kk] if gated else np.ones(b - a))
                hard, gate = render(x8, v8, slot, w, xm)
                r.update(score(gate if gated else hard, ref, oth, name))
                if name.endswith("gated"):
                    r[f"{name}_mean_w"] = float(w.mean())
            rows.append(r)
    return rows


def eval_loop(gen, cleaner, dac, norm, device, max_stimuli=None, max_listens=None, max_blocks=None):
    listens_all = Bn.load_listens()
    test = [l for l in listens_all if l["split"] == "test"]
    stims = sorted({l["mix_file"] for l in test})[:max_stimuli]
    test = [l for l in test if l["mix_file"] in stims][:max_listens]
    print(f"loop: {len(stims)} test stimuli, {len(test)} listens; first decision at {test[0]['times'][0]:.2f} s",
          flush=True)

    # acoustic part
    path = C.OUT_DIR / ("loop_streams.npz" if max_stimuli is None else f"loop_streams_n{max_stimuli}.npz")
    if max_blocks:
        path = path.with_name(path.stem + "_smoke.npz")
    if path.exists():
        z = np.load(path)
        voices = {k: {m: z[f"{k}__{m}"].astype(np.float32) for m in stims} for k in ("gen", "clean")}
        stats = json.loads(str(z["stats"]))
        print(f"acoustic loop: loaded {path.name}", flush=True)
    else:
        ac = Acoustic(gen, cleaner, dac, norm, device)
        n_all = int(C.TRIAL_SAMPLES / C.EEG_FS * C.SR)
        voices, stats = {"gen": {}, "clean": {}}, dict(swaps=0, rebootstraps=0, updates=0, blocks=0)
        for i in range(0, len(stims), C.LOOP_BATCH):
            chunk = stims[i:i + C.LOOP_BATCH]
            mix = np.stack([load_norm(m)[:, :n_all].sum(0) for m in chunk]).astype(np.float32)
            out, st = ac.run(mix, max_blocks)
            for k in voices:
                voices[k].update({m: out[k][j] for j, m in enumerate(chunk)})
            for k in stats:
                stats[k] += st[k]
            print(f"  acoustic loop: {min(i + C.LOOP_BATCH, len(stims))}/{len(stims)} stimuli  {st}", flush=True)
        np.savez(path, stats=json.dumps(stats),
                 **{f"{k}__{m}": v.astype(np.float16) for k in voices for m, v in voices[k].items()})
        del ac
        torch.cuda.empty_cache()
    maps, consist = {}, {}
    for m in stims:
        maps[m], consist[m] = slot_map(voices["clean"][m], m)
    stats["slot_consistency"] = float(np.mean(list(consist.values())))
    print(f"acoustic loop: {stats}", flush=True)
    voices8 = {k: {m: to8k(v) for m, v in d.items()} for k, d in voices.items()}

    # brain part
    margin = Bn.Margin(device, listens_all)
    fp, hp = Bn.load_filter()
    print(f"filter ({C.LOOP_RUN}, fitted on validation by switch_tse): {hp}", flush=True)
    pool, donors = [l for l in listens_all if l["split"] == "test"], []
    for l in test:                                                # same subject, another stimulus
        own = [d for d in pool if d["subject"] == l["subject"] and d["mix_file"] != l["mix_file"]]
        donors.append(own[0] if own else next(d for d in pool if d["mix_file"] != l["mix_file"]))
    dec = {"eeg": ([], []), "shuffled": ([], [])}
    for i in range(0, len(test), C.LOOP_BATCH):
        chunk = test[i:i + C.LOOP_BATCH]
        for name, src in (("eeg", None), ("shuffled", donors[i:i + C.LOOP_BATCH])):
            p, w = brain_loop(chunk, voices["clean"], margin, fp, hp, src)
            dec[name][0].append(p); dec[name][1].append(w)
        print(f"  brain loop: {min(i + C.LOOP_BATCH, len(test))}/{len(test)} listens", flush=True)
    dec = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in dec.items()}

    outputs = [("eeg_hard", "eeg", "clean", False), ("eeg_gated", "eeg", "clean", True),
               ("true_attention", "true", "clean", False),
               ("eeg_hard_gen", "eeg", "gen", False), ("eeg_gated_gen", "eeg", "gen", True),
               ("true_attention_gen", "true", "gen", False),
               ("shuffled_hard", "shuffled", "clean", False), ("shuffled_gated", "shuffled", "clean", True)]
    print("scoring segments ...", flush=True)
    rows = score_listens(test, voices8, maps, dec, outputs)
    keys = [o[0] for o in outputs]
    res = summary(rows, keys)
    talker = lambda l, p: maps[l["mix_file"]][p]
    res["decisions"] = Bn.decision_metrics(test, [talker(l, dec["eeg"][0][i]) for i, l in enumerate(test)])
    res["decisions_shuffled"] = Bn.decision_metrics(test, [talker(l, dec["shuffled"][0][i]) for i, l in enumerate(test)])
    res["mean_w"] = float(np.mean([r["eeg_gated_mean_w"] for r in rows]))
    res.update(acoustic=stats, params=hp, filter_run=C.LOOP_RUN, n_listens=len(test), n_stimuli=len(stims))
    names = {"eeg_hard": "OP3 EEG, hard (always the played voice)", "eeg_gated": "OP3 EEG, gated (unsure -> mixture)",
             "true_attention": "OP2 true attention (perfect decoding), self-made memory",
             "eeg_hard_gen": "OP3 EEG, hard, without cleaner", "eeg_gated_gen": "OP3 EEG, gated, without cleaner",
             "true_attention_gen": "OP2 true attention, without cleaner",
             "shuffled_hard": "control: shuffled EEG, hard", "shuffled_gated": "control: shuffled EEG, gated"}
    mx, d, ds = res["mixture"], res["decisions"], res["decisions_shuffled"]
    lines = ["## OP2 / OP3: closed loop on the test listens (self-made memory, 8 kHz, per true attention segment)", "",
             f"{len(test)} listens of {len(stims)} stimuli, {len(rows)} segments. Mixture SI-SDR {mx['si_sdr']:+.2f} dB, "
             f"STOI {mx['stoi']:.3f}. Filter: switch_tse `{C.LOOP_RUN}` fitted on validation, theta {hp['theta']}, "
             f"refractory {hp['refractory_s']} s, gamma {hp['gamma']}.", "",
             "| Output | SI-SDR (dB) | SI-SDRi (dB) | STOI | Correct talker |", "|---|---|---|---|---|"]
    for k in keys:
        v = res[k]
        acc = f"{100 * v['acc']:.1f} %" if "acc" in v else "–"
        lines.append(f"| {names[k]} | {v['si_sdr']:+.2f} | {v['si_sdri']:+.2f} | {v['stoi']:.3f} | {acc} |")
    lines += ["", f"EEG decisions: played the attended talker {100 * d['acc']:.1f} % of the time (attend-left "
                  f"{100 * d['acc_left']:.1f} %, attend-right {100 * d['acc_right']:.1f} %), Sw-F1 {d['sw_f1']:.3f}, "
                  f"switches / trial {d['switches_per_trial']:.1f} (true {d['true_per_trial']:.1f}); mean gate w "
                  f"{res['mean_w']:.2f}. Shuffled EEG: {100 * ds['acc']:.1f} %, Sw-F1 {ds['sw_f1']:.3f}.",
              f"Acoustic loop: slot consistency {100 * stats['slot_consistency']:.1f} % of 1 s blocks, name swaps "
              f"{stats['swaps']}, memory updates {stats['updates']} / {stats['blocks'] + len(stims)} windows, "
              f"re-bootstraps {stats['rebootstraps']}."]
    for k in ("eeg_gated", "eeg_hard", "true_attention", "shuffled_gated"):
        v = res[k]
        print(f"RESULT loop | {names[k]}: SI-SDR {v['si_sdr']:+.2f} dB (SI-SDRi {v['si_sdri']:+.2f})  STOI {v['stoi']:.3f}",
              flush=True)
    res["segments"] = rows
    return res, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["clean", "loop", "all"], default="all")
    ap.add_argument("--max_stimuli", type=int, default=None)
    ap.add_argument("--max_listens", type=int, default=None)
    ap.add_argument("--no_pesq", action="store_true")
    ap.add_argument("--max_windows", type=int, default=None, help="clean mode: first windows only (smoke tests)")
    ap.add_argument("--max_blocks", type=int, default=None, help="loop: first 1 s blocks only (smoke tests)")
    ap.add_argument("--gen", default="gen_best.pt")
    ap.add_argument("--cleaner", default="cleaner_best.pt")
    args = ap.parse_args()
    device = C.DEVICE
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen = load_generator(C.CKPT_DIR / args.gen, device)
    cleaner = load_cleaner(device, C.CKPT_DIR / args.cleaner)
    dac, norm = FrozenDAC(device), LatentNorm().to(device)
    sfx = f"_n{args.max_stimuli}" if args.max_stimuli else ""
    sfx += "_smoke" if (args.max_windows or args.max_blocks) else ""
    for mode in (("clean", "loop") if args.mode == "all" else (args.mode,)):
        if mode == "clean":
            res, text = eval_clean(gen, cleaner, dac, norm, device, args.max_stimuli, not args.no_pesq, args.max_windows)
        else:
            res, text = eval_loop(gen, cleaner, dac, norm, device, args.max_stimuli, args.max_listens, args.max_blocks)
        tag = f"test_{mode}{sfx}"
        with open(C.OUT_DIR / f"{tag}.json", "w") as f:
            json.dump(res, f, indent=1, default=float)
        (C.OUT_DIR / f"{tag}.md").write_text(text + "\n", encoding="utf-8")
        print("\n" + text + f"\n-> {C.OUT_DIR / tag}.md / .json", flush=True)


if __name__ == "__main__":
    main()
