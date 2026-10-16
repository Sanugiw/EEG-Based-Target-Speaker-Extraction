"""Window metrics. Waveform SI-SDR as in src/diffusion, plus phase-blind versions for mel-based output.

A mel vocoder (pretrained Vocos) reconstructs a plausible phase, not the reference's, so waveform
SI-SDR is meaningless for it (paper Table 3: -25.6 dB) and so is an SI-SDR-based "which talker came
out" test. We therefore score the talker decision on STFT MAGNITUDES:

    mag_si_sdr(est, ref) = SI-SDR between |STFT(est)| and |STFT(ref)| (flattened, no mean removal;
                           32 ms Hann window, 8 ms hop at the metric sample rate)

    correct     = mag_si_sdr(est, target) > mag_si_sdr(est, interferer)       (accuracy)
    correct_wav = si_sdr(est, target)     > si_sdr(est, interferer)           (src/diffusion's test;
                                                                                needs the phase vocoder)
DNSMOS (last section) gives the paper's non-intrusive OVRL / DNSMOS columns.
"""
import hashlib
import urllib.request

import numpy as np
import torch
import torchaudio

import config as C


# ==================================================================================================
# INTRUSIVE METRICS
# ==================================================================================================

def si_sdr(est, ref, eps=1e-8):
    """Scale-invariant SDR in dB (Le Roux et al. 2019). est, ref: (..., N) numpy."""
    est = est - est.mean(-1, keepdims=True)
    ref = ref - ref.mean(-1, keepdims=True)
    a = (est * ref).sum(-1, keepdims=True) / ((ref ** 2).sum(-1, keepdims=True) + eps)
    s = a * ref
    return 10 * np.log10(((s ** 2).sum(-1) + eps) / (((est - s) ** 2).sum(-1) + eps))


def magnitude(x, sr):
    n_fft = int(round(0.032 * sr))
    X = torch.stft(torch.as_tensor(np.asarray(x, np.float32)), n_fft, n_fft // 4,
                   window=torch.hann_window(n_fft), center=True, return_complex=True)
    return X.abs().numpy()


def mag_si_sdr(est, ref, sr, eps=1e-8):
    """SI-SDR of STFT magnitudes (phase-blind), dB."""
    e, r = magnitude(est, sr).reshape(-1), magnitude(ref, sr).reshape(-1)
    a = (e @ r) / (r @ r + eps)
    return float(10 * np.log10(((a * r) ** 2).sum() / (((e - a * r) ** 2).sum() + eps) + eps))


def to_metric_sr(x, sr_in=C.SR, sr_out=C.METRIC_SR):
    """(B, N) tensor / array at sr_in -> numpy at sr_out."""
    x = torch.as_tensor(x).float()
    return (x if sr_in == sr_out else torchaudio.functional.resample(x, sr_in, sr_out)).numpy()


def window_metrics(est, tgt, itf, sr=C.METRIC_SR, with_quality=True):
    """All metrics of one window. est / tgt / itf: (N,) numpy at sr. mixture = tgt + itf."""
    mix = tgt + itf
    m = dict(si_sdr=float(si_sdr(est, tgt)), si_sdr_itf=float(si_sdr(est, itf)), si_sdr_mix=float(si_sdr(mix, tgt)))
    m["si_sdr_i"] = m["si_sdr"] - m["si_sdr_mix"]
    m["correct_wav"] = int(m["si_sdr"] > m["si_sdr_itf"])
    m.update(mag_si_sdr=mag_si_sdr(est, tgt, sr), mag_si_sdr_itf=mag_si_sdr(est, itf, sr),
             mag_si_sdr_mix=mag_si_sdr(mix, tgt, sr))
    m["mag_si_sdr_i"] = m["mag_si_sdr"] - m["mag_si_sdr_mix"]
    # the window is "correct" when the output is closer to the target than to the interfering talker
    m["correct"] = int(m["mag_si_sdr"] > m["mag_si_sdr_itf"])
    m["margin"] = m["mag_si_sdr"] - m["mag_si_sdr_itf"]
    # the same test applied to the unprocessed mixture: whichever talker is louder "wins"
    m["mix_correct"] = int(m["mag_si_sdr_mix"] > mag_si_sdr(mix, itf, sr))
    if with_quality:
        m["pesq"] = _pesq(tgt, est, sr)
        m["stoi"] = _stoi(tgt, est, sr, False)
        m["estoi"] = _stoi(tgt, est, sr, True)
    return m


def _pesq(ref, est, sr):
    try:
        from pesq import pesq
        return float(pesq(sr, ref, est, "nb" if sr == 8000 else "wb"))
    except Exception:          # missing package, or no utterance detected in a quiet window
        return float("nan")


def _stoi(ref, est, sr, extended):
    try:
        from pystoi import stoi
        return float(stoi(ref, est, sr, extended=extended))
    except Exception:
        return float("nan")


# ==================================================================================================
# DNSMOS
# ==================================================================================================
# DNSMOS (Reddy et al., ICASSP 2022), the non-intrusive OVRL / DNSMOS columns of the paper's tables.
#
# A port of Microsoft's reference script DNS-Challenge/DNSMOS/dnsmos_local.py (non-personalised models),
# batched over segments:
#
# * input: 16 kHz waveform. Clips shorter than 9.01 s are tiled until they are long enough (as the
#   reference script does), then scored on 9.01 s segments every 1 s, and the segment scores averaged.
# * sig_bak_ovr.onnx (P.835): raw waveform -> SIG, BAK, OVRL, each mapped by the published polynomial.
#   OVRL is the paper's "OVRL" column.
# * model_v8.onnx (P.808): log mel (120 bins, 20 ms / 10 ms) -> MOS. This is the paper's "DNSMOS" column.
# * clips are scored a few at a time, so memory stays small for thousands of clips.
#
# Models: github.com/microsoft/DNS-Challenge/tree/master/DNSMOS/DNSMOS, downloaded to DNSMOS_DIR.

DNS_SR = 16000
DNS_INPUT_LENGTH = 9.01
DNS_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/"
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class DNSMOS:
    def __init__(self, model_dir=C.DNSMOS_DIR, threads=8):
        import onnxruntime as ort
        model_dir.mkdir(parents=True, exist_ok=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.enable_cpu_mem_arena = False                  # the arena keeps the peak (GBs for big batches)
        sess = {}
        for f in ("sig_bak_ovr.onnx", "model_v8.onnx"):
            if not (model_dir / f).exists():
                urllib.request.urlretrieve(DNS_URL + f, model_dir / f)
            sess[f] = ort.InferenceSession(str(model_dir / f), opts, providers=["CPUExecutionProvider"])
        self.p835, self.p808 = sess["sig_bak_ovr.onnx"], sess["model_v8.onnx"]

    @staticmethod
    def melspec_librosa(seg):
        """The reference P.808 features (librosa); kept to check melspec()."""
        import librosa
        m = librosa.feature.melspectrogram(y=seg, sr=DNS_SR, n_fft=321, hop_length=160, n_mels=120)
        return ((librosa.power_to_db(m, ref=np.max) + 40) / 40).T

    @staticmethod
    def melspec(segs):
        """(B, N) -> (B, frames, 120): librosa.feature.melspectrogram + power_to_db(ref=max, top_db=80), in torch."""
        import librosa
        import torch
        global _MEL_FB
        if "_MEL_FB" not in globals():
            _MEL_FB = torch.from_numpy(librosa.filters.mel(sr=DNS_SR, n_fft=321, n_mels=120))
        x = torch.from_numpy(np.ascontiguousarray(segs, np.float32))
        S = torch.stft(x, 321, 160, window=torch.hann_window(321), center=True, pad_mode="constant",
                       return_complex=True).abs() ** 2
        db = 10 * torch.log10((_MEL_FB @ S).clamp_min(1e-10))
        db = db - db.amax((1, 2), keepdim=True)                         # ref = max of each segment
        db = torch.maximum(db, db.amax((1, 2), keepdim=True) - 80.0)     # top_db
        return ((db + 40) / 40).transpose(1, 2).numpy()

    @staticmethod
    def _segments(audio):
        """The reference segmentation, with repeated segments of tiled short clips counted, not recomputed.

        Returns (distinct segments, how often each occurs). A 2 s clip is doubled to 16 s and cut into
        7 segments every 1 s, but only 2 of them are distinct (the clip repeats every 2 s)."""
        n = int(DNS_INPUT_LENGTH * DNS_SR)
        audio = np.asarray(audio, np.float32)
        while len(audio) < n:
            audio = np.append(audio, audio)
        hops = int(np.floor(len(audio) / DNS_SR) - DNS_INPUT_LENGTH) + 1
        uniq = {}
        for i in range(hops):
            s = audio[int(i * DNS_SR):int((i + DNS_INPUT_LENGTH) * DNS_SR)]
            if len(s) >= n:
                key = hashlib.blake2b(s.tobytes(), digest_size=16).digest()
                uniq[key] = (uniq[key][0], uniq[key][1] + 1) if key in uniq else (s, 1)
        return [s for s, _ in uniq.values()], [c for _, c in uniq.values()]

    def __call__(self, clips, batch=8, chunk=16):
        """clips: list of 1-D 16 kHz arrays -> dict of (len(clips),) arrays: ovrl, sig, bak, p808."""
        parts = [self._score(clips[i:i + chunk], batch) for i in range(0, len(clips), chunk)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _score(self, clips, batch):
        segs, owner, weight = [], [], []
        for k, c in enumerate(clips):
            s, w = self._segments(c)
            segs += s
            owner += [k] * len(s)
            weight += w
        owner, weight = np.array(owner), np.array(weight, float)
        raw, p808 = [], []
        for i in range(0, len(segs), batch):
            x = np.stack(segs[i:i + batch])
            raw.append(self.p835.run(None, {"input_1": x})[0])
            p808.append(self.p808.run(None, {"input_1": self.melspec(x[:, :-160]).astype(np.float32)})[0][:, 0])
        raw, p808 = np.concatenate(raw), np.concatenate(p808)
        per = dict(sig=P_SIG(raw[:, 0]), bak=P_BAK(raw[:, 1]), ovrl=P_OVR(raw[:, 2]), p808=p808)
        return {k: np.array([np.average(v[owner == j], weights=weight[owner == j]) for j in range(len(clips))])
                for k, v in per.items()}


# ==================================================================================================
# AGGREGATION (evaluate.py)
# ==================================================================================================

def paper_table(rows):
    """Rows Mixture / Clean / FlowTSE of the paper's tables, means over windows (or streams)."""
    def mean(k):
        v = np.array([r.get(k, np.nan) for r in rows], float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else float("nan")
    nan = float("nan")
    return {"Mixture": dict(PESQ=mean("mix_pesq16"), ESTOI=mean("mix_estoi16"), SI_SDR=mean("mix_si_sdr16"),
                            OVRL=mean("mix_ovrl"), DNSMOS=mean("mix_dnsmos"), SIM=mean("mix_spk_sim")),
            "Clean": dict(PESQ=nan, ESTOI=nan, SI_SDR=nan, OVRL=mean("ref_ovrl"), DNSMOS=mean("ref_dnsmos"), SIM=nan),
            "FlowTSE": dict(PESQ=mean("pesq16"), ESTOI=mean("estoi16"), SI_SDR=mean("si_sdr16"), OVRL=mean("ovrl"),
                            DNSMOS=mean("dnsmos"), SIM=mean("spk_sim"))}


def summarize(rows, key_fn=None):
    keys = {"si_sdr": "si_sdr", "si_sdr_i": "si_sdr_i", "si_sdr_mix": "si_sdr_mix", "mag_si_sdr": "mag_si_sdr",
            "mag_si_sdr_i": "mag_si_sdr_i", "mag_si_sdr_mix": "mag_si_sdr_mix", "margin": "margin",
            "att_si_sdr": "att_si_sdr", "label_purity": "label_purity", "coverage": "coverage",
            "correct": "acc", "correct_wav": "acc_wav", "correct_spk": "acc_spk", "mix_correct": "mix_acc",
            "spk_sim": "spk_sim", "pesq": "pesq", "stoi": "stoi", "estoi": "estoi",
            "pesq16": "pesq16", "estoi16": "estoi16", "si_sdr16": "si_sdr16", "ovrl": "ovrl", "sig": "sig",
            "bak": "bak", "dnsmos": "dnsmos"}

    def agg(rs):
        out = {"n": len(rs)}
        for k, name in keys.items():
            v = np.array([r.get(k, np.nan) for r in rs], float)
            v = v[np.isfinite(v)]
            out[name] = float(v.mean()) if len(v) else float("nan")
        out["mag_si_sdr_median"] = float(np.median([r["mag_si_sdr"] for r in rs])) if rs else float("nan")
        return out
    if key_fn is None:
        return agg(rows)
    groups = {}
    for r in rows:
        groups.setdefault(key_fn(r), []).append(r)
    return {str(k): agg(v) for k, v in sorted(groups.items())}


def paper_metrics_clips(dns, est16, tgt16, mix16, R=None):
    """The paper's 16 kHz metrics for lists of clips (attention segments or whole listens): PESQ
    (wide-band), ESTOI, SI-SDR against the target and DNSMOS OVRL / P.808 (the estimate scaled to the
    target's RMS first). The mixture / clean scores R do not depend on the model; they are computed
    when R is None. Returns (dict of arrays, R)."""
    lvl = [e * (t.std() / max(e.std(), 1e-8)) for e, t in zip(est16, tgt16)]
    P = {"pesq16": [_pesq(t, e, 16000) for e, t in zip(est16, tgt16)],
         "estoi16": [_stoi(t, e, 16000, True) for e, t in zip(est16, tgt16)],
         "si_sdr16": [float(si_sdr(e, t)) for e, t in zip(est16, tgt16)],
         "mix_si_sdr16": [float(si_sdr(m, t)) for m, t in zip(mix16, tgt16)]}
    for k, v in dns(lvl).items():
        P["dnsmos" if k == "p808" else k] = v
    if R is None:
        R = dict(mix_pesq16=[_pesq(t, m, 16000) for m, t in zip(mix16, tgt16)],
                 mix_estoi16=[_stoi(t, m, 16000, True) for m, t in zip(mix16, tgt16)])
        for name, x in (("mix", mix16), ("ref", tgt16)):
            for k, v in dns(x).items():
                R[f"{name}_{'dnsmos' if k == 'p808' else k}"] = v
        R = {k: np.asarray(v, float) for k, v in R.items()}
    return {k: np.asarray(v, float) for k, v in P.items()} | R, R
