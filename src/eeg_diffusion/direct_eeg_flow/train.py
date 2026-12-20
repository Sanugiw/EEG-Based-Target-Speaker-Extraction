"""Train the direct EEG-conditioned latent flow (resumable). Run from the project root.

    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id smoke --smoke --resume none
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id overfit8 --overfit 8 --resume none
    .venv/bin/python -m src.eeg_diffusion.direct_eeg_flow.train --run_id main --resume auto
    flags: --endpoint_only  --no_waveform  --memory bypass  --batch_size N  --stop_after K

Only DirectFlow is optimised. DAC (encoder, RVQ, decoder), the fitted resampler + conditioner MLP and the cached
NODE_V2 features are frozen; their digests are checked every epoch.
"""
import argparse
import copy
import csv
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from ..solospeech.frozen import ROOT, load_cfg, sha256
from ..solospeech.metrics import si_sdr_torch
from ..solospeech.train import check_cache
from .data import Panel, TrainPairs, collate, load_data
from .frontend import FrontEnd
from .losses import alpha_at, masked_mse, mrstft, neg_si_sdr, sample_interval
from .model import DirectFlow

HERE = Path(__file__).resolve().parent
HIST = ["epoch", "step", "lr", "alpha", "loss", "l_interval", "l_endpoint", "l_sisdr", "l_mrstft", "grad_norm",
        "l_state", "l_align", "pair_frac", "val_sisdr", "val_sisdri", "val_select", "val_sisdr_raw", "sec", "max_mem_gb", "batch", "accum"]


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def load_configs(args):
    cfg = load_cfg(args.config or HERE / "config.yaml")
    base = load_cfg(ROOT / cfg["paths"]["base_config"])
    if args.endpoint_only:
        cfg["loss"]["endpoint_only"] = True
    if args.no_waveform:
        cfg["loss"]["waveform"] = False
    if args.memory:
        cfg["model"]["memory"] = args.memory
    if getattr(args, "regularize", False):                   # the regularised recipe (see README)
        cfg["model"].update(dropout=0.1, cond_dropout=0.1, cond_noise=0.1)
        cfg["data"].update(talker_gain_db=3.0)
        cfg["training"].update(weight_decay=0.05, epochs=80)
    if getattr(args, "rep", False):                          # FastViT-style train-time overparameterization
        cfg["model"]["rep"] = dict(enabled=True, conv_branches=3, lin_branches=2, lin_expand=2)
    if getattr(args, "lr", None) is not None:
        cfg["training"]["learning_rate"] = args.lr
    if getattr(args, "patience", None):
        cfg["training"]["early_stopping_patience"] = args.patience
    if getattr(args, "w_endpoint", None) is not None:      # holds the latent scale that SI-SDR ignores
        cfg["loss"]["w_endpoint"] = args.w_endpoint
    if getattr(args, "w_sisdr", None) is not None:
        cfg["loss"]["w_sisdr"] = args.w_sisdr
    if getattr(args, "oracle", False):                       # ceiling: true attended side replaces the EEG
        cfg["model"].update(cue="oracle", cond_dropout=0.0, cond_noise=0.0)
        cfg["training"]["epochs"] = min(cfg["training"]["epochs"], 40)
    return cfg, base


class Flow:
    """Everything one training / evaluation step needs: frozen front end + trainable model (+ EMA)."""

    def __init__(self, cfg, base, device):
        self.cfg, self.device = cfg, device
        self.fe = FrontEnd(cfg, base, device)
        if cfg["model"].get("arch", "direct") == "markov":           # EEG-MarkovFlow middle block (../markovflow)
            from ..markovflow.model import MarkovFlow
            self.model = MarkovFlow(cfg).to(device)
        else:
            self.model = DirectFlow(cfg).to(device)
        self.wavlm = None
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def inputs(self, b, T_valid):
        zm, zy = self.fe.encode(b["mix"]), self.fe.encode(b["target"])
        T = zm.shape[-1]
        c, p = self.model.cue(*self.fe.condition(b["feats"], T), b["lab50"])
        mask = torch.zeros(zm.shape[0], T, device=zm.device)
        mask[:, T - T_valid:] = 1
        return zm, zy, c, p, mask

    def losses(self, b, alpha, T_valid, n_valid):
        lc = self.cfg["loss"]
        zm, zy, c, p, mask = self.inputs(b, T_valid)
        m, y = self.fe.chart.norm(zm), self.fe.chart.norm(zy)
        u = y - m
        out = {}
        mc = self.cfg["model"]
        if self.model.training and mc.get("cond_noise", 0) > 0:
            c = c + mc["cond_noise"] * c.std((1, 2), keepdim=True) * torch.randn_like(c)
        if self.model.training and mc.get("cond_dropout", 0) > 0:
            keep = (torch.rand(c.shape[0], device=c.device) >= mc["cond_dropout"]).float()
            c, p = c * keep[:, None, None], p * keep[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, a, _ = self.model.smoother(c, p)
            zeros = m.new_zeros(m.shape[0])
            v01 = self.model(m, zeros, zeros + 1, h)                      # deployment endpoint: mixture + EEG only
            if lc.get("w_align", 0) > 0 and hasattr(self.model, "aligned"):
                feat = self.model.aligned()                                    # endpoint features (REPA)
            out["l_endpoint"] = masked_mse(v01, u, mask)
            loss = (1.0 if lc["endpoint_only"] else lc["w_endpoint"]) * out["l_endpoint"]
            if not lc["endpoint_only"]:
                t, r = sample_interval(m.shape[0], m.device)
                v_tr = self.model(m + t[:, None, None] * u, t, r, h)
                if alpha < 1:
                    tau = t + alpha * (r - t)
                    with torch.no_grad():
                        v_tg = alpha * u + (1 - alpha) * self.ema(m + tau[:, None, None] * u, tau, r, h).float()
                else:
                    v_tg = u
                out["l_interval"] = masked_mse(v_tr, v_tg, mask)
                loss = loss + lc["w_interval"] * out["l_interval"]
        if hasattr(self.model, "state_loss") and lc.get("w_state", 0) > 0:
            out["l_state"] = self.model.state_loss(b["lab50"])
            loss = loss + lc["w_state"] * out["l_state"]
        if lc.get("w_align", 0) > 0 and hasattr(self.model, "aligned"):
            tgt = self.target_repr(b["target"])                              # (B, T', 768), frozen WavLM
            n = min(tgt.shape[1], feat.shape[1])
            cos = F.cosine_similarity(feat[:, :n].float(), tgt[:, :n], dim=-1)
            out["l_align"] = -(cos * mask[:, :n]).sum() / mask[:, :n].sum().clamp_min(1)
            loss = loss + lc["w_align"] * out["l_align"]
        if lc["waveform"]:
            Y_hat = self.fe.chart.denorm(m + v01.float())                 # = zm + sigma * v01
            wav = self.fe.decode_grad(Y_hat, b["mix"].shape[-1])[:, -n_valid:]
            ref = b["target"][:, -n_valid:].float()
            valid = (10 * torch.log10(ref.pow(2).mean(-1) + 1e-12) > self.cfg["data"]["silent_db"]).float()
            out["l_sisdr"] = neg_si_sdr(wav, ref, valid)
            out["l_mrstft"] = mrstft(wav, ref, lc["fft_sizes"])
            loss = loss + lc["w_sisdr"] * out["l_sisdr"] + lc["w_mrstft"] * out["l_mrstft"]
        out["loss"] = loss
        out["a_mean"], out["a_min"], out["a_max"] = a.mean(), a.min(), a.max()
        return out

    @torch.no_grad()
    def target_repr(self, wav):
        if self.wavlm is None:
            from transformers import WavLMModel
            self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(self.device).eval()
            for q in self.wavlm.parameters():
                q.requires_grad_(False)
        x = wav.float()
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = self.wavlm(x, output_hidden_states=True).hidden_states[self.cfg["loss"].get("align_layer", 6)]
        return hs.float()

    @torch.no_grad()
    def predict(self, b, model, T_valid, n_valid, eeg="real"):
        """Deployment path on a batch: one evaluation, hard RVQ12 + decoder. eeg: real | none (zero condition)."""
        zm = self.fe.encode(b["mix"])
        c, p = model.cue(*self.fe.condition(b["feats"], zm.shape[-1]), b["lab50"])
        if eeg == "none":
            c, p = torch.zeros_like(c), torch.zeros_like(p)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, a = model.endpoint(self.fe.chart.norm(zm), c, p)
        Y = zm + self.fe.chart.sigma * v.float()
        return self.fe.decode(Y, b["mix"].shape[-1])[:, -n_valid:], a


class Trainer:
    def __init__(self, args):
        self.args = args
        cfg, base = load_configs(args)
        tr = cfg["training"]
        if args.epochs:
            tr["epochs"] = args.epochs
        if args.smoke:
            tr.update(epochs=args.epochs or 2, steps_per_epoch=3, val_windows=8, val_every=1, snapshot_every=1)
        self.cfg, self.base, self.tr = cfg, base, tr
        self.device = args.device
        self.run_id = args.run_id
        self.dir = ROOT / cfg["paths"]["checkpoints"] / self.run_id
        if self.dir.resolve().parent.name not in ("direct_eeg_flow", "markovflow"):
            raise RuntimeError(f"refusing to write outside checkpoints/eeg_diffusion/{{direct_eeg_flow,markovflow}}: {self.dir}")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache_meta = check_cache(base)
        self.data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
        torch.manual_seed(tr["seed"])
        self.flow = Flow(cfg, base, self.device)
        self.model, self.ema, self.fe = self.flow.model, self.flow.ema, self.flow.fe
        self.train_ds = TrainPairs(self.data, cfg)
        self.val_ds = Panel(self.data, cfg, "val", tr["val_windows"])
        self.T_valid, self.n_valid = self.train_ds.c.T_valid, self.data.win
        self.batch, self.accum = self.pick_batch(args.batch_size or tr["batch_size"])
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
        self.total = tr["epochs"] * tr["steps_per_epoch"]
        warm = max(1, int(tr["warmup_frac"] * self.total))
        f = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, self.total - warm))))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, f)
        self.epoch, self.step, self.checks_since_best = 0, 0, 0
        self.best = dict(val_sisdr=-1e9, epoch=0, step=0)
        self.resume(args.resume)
        self.write_static()

    # ------------------------------------------------------------ setup
    def report(self):
        tr = {k: sum(p.numel() for p in v.parameters()) for k, v in self.model.named_children()}
        return dict(trainable=sum(p.numel() for p in self.model.parameters()), trainable_groups=tr,
                    frozen_trainable_counts=self.fe.trainable_counts(),
                    frozen_total=dict(dac=sum(p.numel() for p in self.fe.dac.parameters()),
                                      conditioner=sum(p.numel() for p in self.fe.cond.parameters())))

    def try_batch(self, n):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        b = to_dev(collate([self.train_ds.c.get(*self.val_ds.fixed[i % len(self.val_ds)]) for i in range(n)]), self.device)
        out = self.flow.losses(b, 0.5, self.T_valid, self.n_valid)
        out["loss"].backward()
        self.model.zero_grad(set_to_none=True)
        return torch.cuda.max_memory_allocated()

    def pick_batch(self, spec):
        eff = self.tr["effective_batch"]
        if spec != "auto":
            n = int(spec)
            return n, max(1, eff // n)
        free, _ = torch.cuda.mem_get_info()
        best = 2
        for n in (2, 4, 8, 16, 32):
            try:
                if self.try_batch(n) > 0.85 * free:
                    break
            except RuntimeError as e:                                  # DAC's TorchScript snake wraps the OOM
                if "out of memory" not in str(e):
                    raise
                self.model.zero_grad(set_to_none=True)
                break
            best = n
        torch.cuda.empty_cache()
        print(f"batch: micro {best}, accumulation {max(1, eff // best)} (free GPU {free / 2 ** 30:.1f} GiB)", flush=True)
        return best, max(1, eff // best)

    def write_static(self):
        run = copy.deepcopy(self.cfg)
        run["run"] = dict(run_id=self.run_id, batch=self.batch, accum=self.accum, params=self.report(),
                          frontend=self.fe.meta, frozen_digests=self.fe.digests, node_ckpt_sha256=self.cache_meta["node_ckpt_sha256"],
                          split=dict(val=self.cache_meta["val_trial_ids"], test=self.cache_meta["test_trial_ids"],
                                     n_listens=self.cache_meta["n_listens"]), git=git_rev(),
                          layout=dict(audio_samples=self.train_ds.c.n, dac_frames=self.train_ds.c.T,
                                      scored_frames=self.T_valid, eeg_frames=self.train_ds.c.n * 64 // 16000 + 64,
                                      latent="[B,1024,T]", condition="[B,T,256] (internally; conditioner output)"))
        (self.dir / "config.yaml").write_text(yaml.safe_dump(run, sort_keys=False))
        if not (self.dir / "environment.txt").exists():
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            (self.dir / "environment.txt").write_text(f"python {platform.python_version()}\ntorch {torch.__version__} "
                                                      f"cuda {torch.version.cuda}\ngpu {gpu}\nhost {platform.node()}\n")
        print("run:", json.dumps(run["run"], default=str), flush=True)

    # ------------------------------------------------------------ checkpoints
    def state(self):
        return dict(model=self.model.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(),
                    sched=self.sched.state_dict(), scaler=None, epoch=self.epoch, step=self.step, best=self.best,
                    checks_since_best=self.checks_since_best, rng=rng_state(), cfg=self.cfg, batch=self.batch,
                    accum=self.accum, frontend=self.fe.meta, frozen_digests=self.fe.digests, git=git_rev(),
                    run_id=self.run_id)

    def weights(self):
        return dict(ema=self.ema.state_dict(), model=self.model.state_dict(), cfg=self.cfg, epoch=self.epoch,
                    step=self.step, best=self.best, frontend=self.fe.meta, run_id=self.run_id)

    def resume(self, how):
        path = None
        if how == "auto":
            path = self.dir / "last.pt" if (self.dir / "last.pt").exists() else None
        elif how not in (None, "none"):
            path = Path(how)
        if path is None:
            for f in ("training_history.csv",):
                (self.dir / f).unlink(missing_ok=True)
            print(f"fresh run -> {self.dir}", flush=True)
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for k in ("model", "loss"):
            if ck["cfg"][k] != self.cfg[k]:
                raise RuntimeError(f"{path}: {k} config differs from the current one")
        if ck["frozen_digests"] != self.fe.digests or ck["frontend"]["conditioner_sha256"] != self.fe.meta["conditioner_sha256"]:
            raise RuntimeError(f"{path}: frozen front end differs")
        self.model.load_state_dict(ck["model"])
        self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.epoch, self.step, self.best = ck["epoch"], ck["step"], ck["best"]
        self.checks_since_best = ck["checks_since_best"]
        s = ck["rng"]
        random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
        if s["cuda"] is not None:
            torch.cuda.set_rng_state_all(s["cuda"])
        print(f"resumed {path} at epoch {self.epoch}, step {self.step}, best {self.best}", flush=True)

    # ------------------------------------------------------------ loop
    def next_batch(self):
        try:
            return next(self.it)
        except (StopIteration, AttributeError):
            self.it = iter(DataLoader(self.train_ds, batch_size=max(1, self.batch // 2), collate_fn=collate,
                                      num_workers=self.tr["num_workers"], pin_memory=True))
            return next(self.it)

    @torch.no_grad()
    def ema_update(self):
        d = self.tr["ema_decay"]
        for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
            pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        for be, bm in zip(self.ema.buffers(), self.model.buffers()):   # BatchNorm statistics of the rep branches
            be.copy_(bm)

    def train_epoch(self):
        self.model.train()
        keys = ["loss", "l_interval", "l_endpoint", "l_sisdr", "l_mrstft", "l_state", "l_align"]
        acc, gn, pairs, a_rng = {k: [] for k in keys}, [], [], [1.0, 0.0]
        for _ in range(self.tr["steps_per_epoch"]):
            alpha = alpha_at(self.step, self.total, self.cfg["loss"])
            for _ in range(self.accum):
                b = to_dev(self.next_batch(), self.device)
                pairs.append(float(((b["mix"][0::2] == b["mix"][1::2]).all(-1) & (b["li"][0::2] != b["li"][1::2])).float().mean()))
                out = self.flow.losses(b, alpha, self.T_valid, self.n_valid)
                (out["loss"] / self.accum).backward()
                for k in keys:
                    if k in out:
                        acc[k].append(out[k].item())
                a_rng = [min(a_rng[0], out["a_min"].item()), max(a_rng[1], out["a_max"].item())]
            gn.append(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tr["gradient_clip_norm"]).item())
            self.opt.step()
            self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            self.ema_update()
        row = {k: float(np.mean(v)) for k, v in acc.items() if v}
        row.update(grad_norm=float(np.mean(gn)), pair_frac=float(np.mean(pairs)), alpha=alpha, a_range=a_rng)
        return row

    @torch.no_grad()
    def recalibrate_bn(self, model, n_batches=64):
        """Re-estimate BatchNorm statistics for averaged (EMA) weights: the raw model's statistics do not fit them."""
        bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        if not bns:
            return
        model.eval()
        for m in bns:
            m.reset_running_stats(); m.momentum = None; m.train()      # cumulative average over the pass
        for _ in range(n_batches):
            self.flow.predict(to_dev(self.next_batch(), self.device), model, self.T_valid, self.n_valid)
        for m in bns:
            m.momentum = 0.1; m.eval()

    @torch.no_grad()
    def validate(self, model):
        s, si, sel = [], [], []
        for i in range(0, len(self.val_ds), 16):
            b = to_dev(collate([self.val_ds[j] for j in range(i, min(len(self.val_ds), i + 16))]), self.device)
            y, _ = self.flow.predict(b, model, self.T_valid, self.n_valid)
            ref, mix, oth = (b[k][:, -self.n_valid:].float() for k in ("target", "mix", "other"))
            a = si_sdr_torch(y, ref)
            s.append(a); si.append(a - si_sdr_torch(mix, ref)); sel.append((a > si_sdr_torch(y, oth)).float())
        return torch.cat(s).mean().item(), torch.cat(si).mean().item(), torch.cat(sel).mean().item()

    def log(self, row):
        path = self.dir / "training_history.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HIST, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in HIST})

    def run(self):
        tr = self.tr
        stop_at = self.epoch + self.args.stop_after if self.args.stop_after else None
        while self.epoch < tr["epochs"]:
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            row = self.train_epoch()
            self.epoch += 1
            row.update(epoch=self.epoch, step=self.step, lr=self.sched.get_last_lr()[0], batch=self.batch, accum=self.accum)
            if self.epoch % tr["val_every"] == 0 or self.epoch == tr["epochs"]:
                self.recalibrate_bn(self.ema)
                row["val_sisdr"], row["val_sisdri"], row["val_select"] = self.validate(self.ema)
                self.model.eval()
                raw = self.validate(self.model)
                row["val_sisdr_raw"] = raw[0]
                use_raw = raw[0] > row["val_sisdr"]          # keep whichever weights score higher
                score, sisdri, sel = raw if use_raw else (row["val_sisdr"], row["val_sisdri"], row["val_select"])
                if score > self.best["val_sisdr"]:
                    self.best = dict(val_sisdr=score, val_sisdri=sisdri, val_select=sel, epoch=self.epoch,
                                     step=self.step, weights="raw" if use_raw else "ema")
                    self.checks_since_best = 0
                    w = self.weights()
                    if use_raw:                              # evaluate/stream load the "ema" key
                        w["ema"] = self.model.state_dict()
                    atomic_save(w, self.dir / "best_sisdr.pt")
                else:
                    self.checks_since_best += 1
            row["sec"] = time.time() - t0
            row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            self.fe.check_frozen()
            self.log(row)
            atomic_save(self.state(), self.dir / "last.pt")
            if self.epoch % tr["snapshot_every"] == 0:
                atomic_save(self.weights(), self.dir / f"epoch_{self.epoch:04d}.pt")
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            if self.checks_since_best >= tr["early_stopping_patience"]:
                print(f"early stop: {self.checks_since_best} validation checks without improvement", flush=True)
                break
            if stop_at and self.epoch >= stop_at:
                break
        (self.dir / "DONE").write_text(json.dumps(self.best)) if self.epoch >= tr["epochs"] or \
            self.checks_since_best >= tr["early_stopping_patience"] else None


# ================================================================ overfit diagnostic
def overfit(args):
    cfg, base = load_configs(args)
    cfg["data"].update(gain_db=0.0)
    device = args.device
    out_dir = ROOT / cfg["paths"]["checkpoints"] / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(base, ROOT / base["paths"]["cache"] / "eeg_feats.npy")
    torch.manual_seed(cfg["training"]["seed"])
    flow = Flow(cfg, base, device)
    ds = Panel(data, cfg, "train", args.overfit, seed=7)
    b = to_dev(collate([ds[i] for i in range(len(ds))]), device)
    T_valid, n_valid = ds.c.T_valid, data.win
    steps, checks = args.overfit_steps, sorted({0, 100, 400, args.overfit_steps})
    opt = torch.optim.AdamW(flow.model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=0.0)
    warm = 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    d0 = flow.fe.digest()
    ref, mix = b["target"][:, -n_valid:].float(), b["mix"][:, -n_valid:].float()
    # ground-truth DAC round trip of the same windows (reference, not a bound)
    gt = flow.fe.decode(flow.fe.encode(b["target"]), b["mix"].shape[-1])[:, -n_valid:]
    res = dict(n=len(ds), dac_roundtrip_sisdr=si_sdr_torch(gt, ref).mean().item(),
               mixture_sisdr=si_sdr_torch(mix, ref).mean().item(), checks=[])
    for s in range(steps + 1):
        if s in checks:
            row = dict(step=s)
            for name, mdl in (("raw", flow.model), ("ema", flow.ema)):
                mdl.eval()
                y, _ = flow.predict(b, mdl, T_valid, n_valid)
                v = si_sdr_torch(y, ref)
                row[f"{name}_sisdr"], row[f"{name}_sisdri"] = v.mean().item(), (v - si_sdr_torch(mix, ref)).mean().item()
            print(json.dumps(row), flush=True)
            res["checks"].append(row)
        if s == steps:
            break
        flow.model.train()
        mb = args.overfit_micro
        for i in range(0, len(ds), mb):
            out = flow.losses({k: v[i:i + mb] for k, v in b.items()}, alpha_at(s, steps, cfg["loss"]), T_valid, n_valid)
            (out["loss"] * min(mb, len(ds) - i) / len(ds)).backward()
        gn = torch.nn.utils.clip_grad_norm_(flow.model.parameters(), 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for pe, pm in zip(flow.ema.parameters(), flow.model.parameters()):
                pe.mul_(0.99).add_(pm, alpha=0.01)                    # faster EMA for a 400-step diagnostic
        if s % 25 == 0:
            print(f"step {s} " + " ".join(f"{k} {v.item():.4f}" for k, v in out.items()) + f" grad {gn:.3f}", flush=True)
    assert flow.fe.digest() == d0, "frozen modules changed"
    res["frozen_unchanged"] = True
    res["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    (out_dir / "overfit.json").write_text(json.dumps(res, indent=1))
    torch.save(dict(ema=flow.ema.state_dict(), model=flow.model.state_dict(), cfg=cfg, frontend=flow.fe.meta,
                    epoch=0, step=steps), out_dir / "diagnostic.pt")
    print("overfit ->", out_dir / "overfit.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run_id", default="main")
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", default=None)
    ap.add_argument("--stop_after", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--overfit_steps", type=int, default=400)
    ap.add_argument("--overfit_micro", type=int, default=4, help="micro-batch for the overfit diagnostic")
    ap.add_argument("--endpoint_only", action="store_true")
    ap.add_argument("--no_waveform", action="store_true")
    ap.add_argument("--memory", default=None, help="adaptive | bypass")
    ap.add_argument("--regularize", action="store_true", help="dropout, EEG-condition dropout/noise, talker-gain "
                    "augmentation, weight decay 0.05, 80-epoch schedule")
    ap.add_argument("--rep", action="store_true", help="train-time overparameterization (rep.py), fused for testing")
    ap.add_argument("--lr", type=float, default=None, help="peak learning rate (config: 2e-4)")
    ap.add_argument("--w_endpoint", type=float, default=None, help="weight of the endpoint latent MSE (config 0.5)")
    ap.add_argument("--w_sisdr", type=float, default=None, help="weight of the -SI-SDR waveform loss")
    ap.add_argument("--patience", type=int, default=None, help="early stopping: validation checks without improvement")
    ap.add_argument("--oracle", action="store_true", help="ceiling run: true attended side as the cue")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.overfit:
        overfit(args)
    else:
        Trainer(args).run()


if __name__ == "__main__":
    main()
