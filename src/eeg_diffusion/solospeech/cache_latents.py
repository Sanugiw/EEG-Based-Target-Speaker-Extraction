"""Build the cache: frozen NODE_V2 features per listen, DAC latent statistics (train only), DAC checks.

    python -m src.eeg_diffusion.solospeech.cache_latents            # from the project root (~5 min)

cache/eeg_diffusion/solospeech/
    eeg_feats.npy       (1080, 3840, 66) float16 in listens.json order: e_full (64), ear logit, hazard logit at 64 Hz,
                        whole trials from t = 0 (zf / slow states are not cached: unused by the conditioning, ~0.8 GB)
    latent_stats.pt     per-channel mean / std of the DAC latent of mixtures and of attended targets (train windows)
    meta.json           NODE_V2 checkpoint + sha256, encoder digest, listens hash, split, config used
    dac_check.json      DAC round trip (12 codebooks vs continuous, delay) and switched-waveform vs switched-latent test
DAC latents themselves are encoded on the fly on the GPU (a cache of every listen's attended latent would be ~6.5 GB).
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from .dataset import NODE_CACHE, Data, Windows
from .frozen import ROOT, NodeV2, frozen_dac, load_cfg, param_digest, sha256, si_sdr_np

VAL = [3, 11, 19, 27, 35, 43, 51, 59]
TEST = [7, 15, 23, 31, 39, 47, 55, 61]


def cache_dir(cfg):
    return ROOT / cfg["paths"]["cache"]


def node_features(cfg, device):
    node = NodeV2(ROOT / cfg["paths"]["node_ckpt"], device)
    digest = param_digest(node.enc)
    listens = node.store.listens
    out = np.lib.format.open_memmap(cache_dir(cfg) / "eeg_feats.npy.tmp", mode="w+", dtype=np.float16,
                                    shape=(len(listens), 3840, 66))
    for i in range(0, len(listens), 24):
        o = node(listens[i:i + 24])
        f = torch.cat([o["e_full"], o["ear"][..., None], o["haz_full"][..., None]], -1)
        out[i:i + f.shape[0]] = f.cpu().numpy().astype(np.float16)
    out.flush()
    del out
    (cache_dir(cfg) / "eeg_feats.npy.tmp").rename(cache_dir(cfg) / "eeg_feats.npy")
    assert param_digest(node.enc) == digest, "NODE_V2 changed during feature extraction"
    return node, digest


@torch.no_grad()
def latent_stats(cfg, data, dac, device):
    ds = Windows(data, cfg, "train", train=False, n_fixed=cfg["data"]["stats_windows"], seed=123)
    acc = {k: torch.zeros(2, 1024, dtype=torch.float64, device=device) for k in ("mix", "target")}
    n = 0
    for i in range(0, len(ds), 8):
        b = [ds[j] for j in range(i, min(len(ds), i + 8))]
        for k in acc:
            z = dac.encode(torch.stack([x[k] for x in b]).float().to(device)).double()
            acc[k] += torch.stack([z.sum((0, 2)), (z ** 2).sum((0, 2))])
        n += len(b) * z.shape[-1]
    st = {}
    for k, a in acc.items():
        mean = a[0] / n
        st[k] = dict(mean=mean.float().cpu(), std=(a[1] / n - mean ** 2).clamp_min(1e-8).sqrt().float().cpu())
    return st


@torch.no_grad()
def dac_check(data, dac, device, seconds=20):
    """Round trip on the validation stimuli; and encoding the switched waveform vs switching per-talker latents."""
    rows = []
    vals = sorted({l["mix_file"] for l in data.split("val")})
    for m in vals:
        x = torch.from_numpy(data.audio[m][:, :seconds * data.sr]).to(device)
        sig = dict(left=x[0], right=x[1], mixture=x[0] + x[1])
        for name, w in sig.items():
            z = dac.encode(w[None])
            y12 = dac.decode(z, w.shape[-1])[0].cpu().numpy()
            yc = dac.decode_continuous(z, w.shape[-1])[0].cpu().numpy()
            ref = w.cpu().numpy()
            rows.append(dict(stim=m, signal=name, q12=float(si_sdr_np(y12, ref)), continuous=float(si_sdr_np(yc, ref))))
    summ = {f"{s}_{k}": float(np.mean([r[k] for r in rows if r["signal"] == s]))
            for s in ("left", "right", "mixture") for k in ("q12", "continuous")}

    eq = []
    for l in data.split("val")[:24]:
        starts, flags = data.window_starts(l, {"grid_s": 0.5, "warmup_s": 2.0})
        if not flags.any():
            continue
        s0 = int(starts[np.flatnonzero(flags)[0]])
        mix, att, _ = data.streams(l, s0, data.win)
        x = data.audio[l["mix_file"]][:, s0:s0 + data.win]
        z_att = dac.encode(torch.from_numpy(att)[None].to(device))[0]
        z_lr = dac.encode(torch.from_numpy(x).to(device))
        lab50 = torch.from_numpy(data.label50(l, s0, z_att.shape[-1])).to(device)
        z_sw = torch.where(lab50[None] == 0, z_lr[0], z_lr[1])
        rel = ((z_sw - z_att).norm() / z_att.norm()).item()
        ref = torch.from_numpy(att)[None].to(device)
        y_att = dac.decode(z_att[None], data.win)[0].cpu().numpy()
        y_sw = dac.decode(z_sw[None], data.win)[0].cpu().numpy()
        eq.append(dict(rel_latent_diff=rel, sisdr_switched_waveform=float(si_sdr_np(y_att, att)),
                       sisdr_switched_latents=float(si_sdr_np(y_sw, att))))
    eqs = {k: float(np.mean([e[k] for e in eq])) for k in eq[0]}
    return dict(delay_samples=int(dac.delay), seconds=seconds, mean=summ, rows=rows, switch_equivalence=eqs,
                n_switch_windows=len(eq))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    cd = cache_dir(cfg)
    cd.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if args.force or not (cd / "eeg_feats.npy").exists():
        node, digest = node_features(cfg, args.device)
        node_meta = node.meta
        del node
    else:
        meta_old = json.loads((cd / "meta.json").read_text())
        digest, node_meta = meta_old["node_digest"], meta_old["node_meta"]
    print(f"NODE_V2 features: {time.time() - t:.0f} s", flush=True)

    data = Data(cfg, cd / "eeg_feats.npy")
    for l in data.listens:
        want = "test" if l["trial_id"] in TEST else ("val" if l["trial_id"] in VAL else "train")
        assert l["split"] == want
    dac = frozen_dac(args.device)
    stats = latent_stats(cfg, data, dac, args.device)
    torch.save(stats, cd / "latent_stats.pt")
    print(f"latent stats: {time.time() - t:.0f} s", flush=True)
    chk = dac_check(data, dac, args.device)
    (cd / "dac_check.json").write_text(json.dumps(chk, indent=1))
    print("DAC check:", json.dumps(chk["mean"]), chk["switch_equivalence"], "delay", chk["delay_samples"])

    listens_sha = hashlib.sha256((NODE_CACHE / "listens.json").read_bytes()).hexdigest()
    ckpt = ROOT / cfg["paths"]["node_ckpt"]
    meta = dict(node_ckpt=str(ckpt.relative_to(ROOT)), node_ckpt_sha256=sha256(ckpt), node_digest=digest,
                node_meta=node_meta, listens_sha256=listens_sha, val_trial_ids=VAL, test_trial_ids=TEST,
                n_listens={s: len(data.split(s)) for s in ("train", "val", "test")},
                features=["e_full(64)", "ear_logit", "haz_logit"], fs=64, dac_delay=int(dac.delay),
                stats_from="train windows only", data_cfg=cfg["data"], created=time.strftime("%Y-%m-%d %H:%M"))
    (cd / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t:.0f} s -> {cd}")


if __name__ == "__main__":
    main()
