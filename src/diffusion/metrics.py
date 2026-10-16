"""Window metrics: SI-SDR / SI-SDRi (paper), speaker-selection accuracy, PESQ (NB), STOI."""
import numpy as np

import config as C


def si_sdr(est, ref, eps=1e-8):
    """Scale-invariant SDR in dB (Le Roux et al. 2019). est, ref: (..., N) numpy."""
    est = est - est.mean(-1, keepdims=True)
    ref = ref - ref.mean(-1, keepdims=True)
    a = (est * ref).sum(-1, keepdims=True) / ((ref ** 2).sum(-1, keepdims=True) + eps)
    s = a * ref
    return 10 * np.log10(((s ** 2).sum(-1) + eps) / (((est - s) ** 2).sum(-1) + eps))


def window_metrics(est, tgt, itf, with_quality=True):
    """All metrics of one window. est / tgt / itf: (N,) numpy at C.SR. mixture = tgt + itf."""
    mix = tgt + itf
    m = dict(si_sdr=float(si_sdr(est, tgt)), si_sdr_itf=float(si_sdr(est, itf)),
             si_sdr_mix=float(si_sdr(mix, tgt)))
    m["si_sdr_i"] = m["si_sdr"] - m["si_sdr_mix"]
    # the window is "correct" when the output is closer to the target than to the interfering talker
    m["correct"] = int(m["si_sdr"] > m["si_sdr_itf"])
    m["margin"] = m["si_sdr"] - m["si_sdr_itf"]
    if with_quality:
        m["pesq"] = _pesq(tgt, est)
        m["stoi"] = _stoi(tgt, est)
    return m


def _pesq(ref, est):
    try:
        from pesq import pesq
        return float(pesq(C.SR, ref, est, "nb"))
    except Exception:          # missing package, or no utterance detected in a quiet window
        return float("nan")


def _stoi(ref, est):
    try:
        from pystoi import stoi
        return float(stoi(ref, est, C.SR, extended=False))
    except Exception:
        return float("nan")
