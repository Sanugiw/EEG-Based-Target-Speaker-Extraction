"""Target speaker extraction with a trained DiffSpEx model: mixture + e_ts -> target waveform."""
import torch

import config as C
import spec
from model import DiffSpEx
from sde import OUVESDE, sample


def load_model(path=C.CHECKPOINT, device=C.DEVICE, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DiffSpEx(OUVESDE(), **ck.get("model_kw", {})).to(device)
    model.load_state_dict(ck["ema"] if ema and "ema" in ck else ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def extract(model, mixture, emb, n_steps=C.N_STEPS, snr=C.SNR, batch=32, return_traj=False):
    """mixture (B, N) float, emb (B, 192) -> estimated target waveform (B, N) on CPU.

    Runs the reverse SDE (Eq. 10) from x_T ~ N(y, sigma(T)^2) with the predictor-corrector sampler.
    """
    dev = next(model.parameters()).device
    outs, trajs = [], []
    for i in range(0, mixture.shape[0], batch):
        y_w = mixture[i:i + batch].to(dev).float()
        e = emb[i:i + batch].to(dev).float()
        _, y, norm, n = spec.to_specs(y_w, y_w)
        score_fn = lambda x, t: model.score(x, y, t, e)
        res = sample(score_fn, model.sde, y, n_steps=n_steps, snr=snr, return_traj=return_traj)
        x0 = res[0] if return_traj else res
        if return_traj:
            trajs.append(res[1])
        outs.append((spec.istft(x0, spec.padded_len(n))[:, :n] * norm).cpu())
    est = torch.cat(outs)
    return (est, trajs) if return_traj else est
