"""Train the EEG-conditioned latent diffusion extractor (resumable).

    python -m src.eeg_diffusion.solospeech.train --cond e_ear_haz --run_id proposed --resume auto
    python -m src.eeg_diffusion.solospeech.train --cond none --run_id noeeg --resume auto
    python -m src.eeg_diffusion.solospeech.train --resume checkpoints/eeg_diffusion/solospeech/proposed/last.pt
    python -m src.eeg_diffusion.solospeech.train --run_id smoke --smoke --resume none
    python -m src.eeg_diffusion.solospeech.train --run_id overfit --overfit 8 --resume none

Only the conditioner (EEG resampler + projection) and the uDiT are optimised; NODE_V2 runs offline (cached
features, fingerprint checked) and DAC is frozen (fingerprint checked every epoch).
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
import yaml
from torch.utils.data import DataLoader

from .dataset import Data, Windows, load_ecapa
from .frozen import ROOT, frozen_dac, load_cfg, param_digest, sha256
from .metrics import si_sdr_torch
from .model import Extractor
from .w2v import make_codec, stats_path
from .drift import DriftExtractor
from .sde import SDEExtractor

HIST_COLS = ["epoch", "step", "train_loss", "val_loss", "val_sisdr", "val_sisdri", "val_select", "lr", "sec",
             "max_mem_gb", "batch", "accum"]


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def check_cache(cfg):
    cd = ROOT / cfg["paths"]["cache"]
    meta = json.loads((cd / "meta.json").read_text())
    ckpt = ROOT / cfg["paths"]["node_ckpt"]
    if meta["node_ckpt"] != str(ckpt.relative_to(ROOT)) or meta["node_ckpt_sha256"] != sha256(ckpt):
        raise RuntimeError("cache built from a different NODE_V2 checkpoint: rerun cache_latents --force")
    for k in ("win_s", "eeg_ctx_s", "warmup_s", "grid_s", "node_fs", "latent_fs"):
        if meta["data_cfg"][k] != cfg["data"][k]:
            raise RuntimeError(f"cache data config differs in {k}: rerun cache_latents --force")
    return meta


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


class Trainer:
    def __init__(self, args):
        cfg = load_cfg(args.config)
        if args.cond:
            cfg["model"]["cond"] = args.cond
        if args.generator and args.generator != "ddim":
            cfg["model"]["generator"] = args.generator   # ddim (default) | drift | sde (DiffSpEx OUVE score SDE)
        if cfg["model"].get("generator") == "sde":
            cfg["diffusion"]["sampler"] = "pc_ouve"
            cfg["diffusion"]["num_inference_steps"] = cfg["sde"]["steps"]
        if args.regularize:                              # overfitting controls (see sde.py / README)
            cfg["regularization"] = dict(cond_dropout=0.05, cond_noise=0.1)
            cfg["training"].update(weight_decay=0.05, epochs=args.epochs or 100)
        if args.speech and args.speech != "dac":
            cfg["model"]["speech"] = args.speech       # speech encoders: dac (default) | w2v (+ bridge to DAC)
        tr = cfg["training"]
        if args.epochs:
            tr["epochs"] = args.epochs
        if args.steps_per_epoch:
            tr["steps_per_epoch"] = args.steps_per_epoch
        if args.smoke:
            tr.update(epochs=args.epochs or 3, steps_per_epoch=4, val_windows=8, val_loss_windows=16, val_every=1,
                      periodic_every=2, warmup_steps=4)
        if args.overfit:
            tr.update(val_every=args.val_every or 5, warmup_steps=50, val_windows=args.overfit,
                      val_loss_windows=args.overfit)
        self.cfg, self.tr, self.args = cfg, tr, args
        self.device = args.device
        self.run_id = args.run_id or cfg["model"]["cond"]
        self.dir = ROOT / cfg["paths"]["checkpoints"] / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)

        self.meta = check_cache(cfg)
        cd = ROOT / cfg["paths"]["cache"]
        self.stats = torch.load(stats_path(cfg))
        self.data = Data(cfg, cd / "eeg_feats.npy")
        self.oracle = cfg["model"]["cond"] == "oracle"
        ecapa = load_ecapa() if self.oracle else None
        self.train_ds = Windows(self.data, cfg, "train", train=True, seed=tr["seed"], ecapa=ecapa)
        if args.overfit:
            self.train_ds = Windows(self.data, cfg, "train", train=False, n_fixed=args.overfit, seed=7, ecapa=ecapa)
            self.val_ds = self.train_ds
            self.val_loss_ds = self.train_ds
        else:
            self.val_ds = Windows(self.data, cfg, "val", train=False, n_fixed=tr["val_windows"], seed=1, ecapa=ecapa)
            self.val_loss_ds = Windows(self.data, cfg, "val", train=False, n_fixed=tr["val_loss_windows"], seed=2,
                                       ecapa=ecapa)

        torch.manual_seed(tr["seed"])
        self.dac = make_codec(cfg, self.device)
        self.dac_digest = param_digest(self.dac.dac)
        Model = dict(drift=DriftExtractor, sde=SDEExtractor).get(cfg["model"].get("generator", "ddim"), Extractor)
        self.model = Model(cfg, self.stats).to(self.device)
        if args.init:                                             # start from trained weights (EMA of a run)
            ck = torch.load(ROOT / args.init, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["ema"])
            print(f"initialised from {args.init} (epoch {ck['epoch']})", flush=True)
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.params = self.param_report()

        self.batch, self.accum = self.pick_batch(args.batch_size or tr["batch_size"])
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=tr["learning_rate"],
                                     weight_decay=tr["weight_decay"])
        total = tr["epochs"] * tr["steps_per_epoch"]
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(tr["warmup_steps"], total))
        self.epoch, self.step = 0, 0
        self.best = dict(val_sisdri=-1e9, val_loss=1e9, best_epoch=0)
        self.resume(args.resume)
        self.write_static()

    # ------------------------------------------------------------ setup helpers
    def param_report(self):
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        groups = {"conditioner": self.model.cond, "udit": self.model.net}
        node_ck = torch.load(ROOT / self.cfg["paths"]["node_ckpt"], map_location="cpu", weights_only=False)["model"]
        node = sum(v.numel() for k, v in node_ck.items() if k.startswith("enc.") and v.dtype.is_floating_point)
        dac = sum(p.numel() for p in self.dac.dac.parameters())
        rep = dict(trainable=trainable, **{f"trainable_{k}": sum(p.numel() for p in m.parameters() if p.requires_grad)
                                           for k, m in groups.items()},
                   frozen_dac=dac, frozen_node_v2_encoder=node, frozen=dac + node, total=trainable + dac + node)
        print("parameters:", json.dumps(rep), flush=True)
        return rep

    def fake_batch(self, n):
        x = torch.randn(n, self.data.win, device=self.device) * 0.05
        T = self.data.win * self.data.lat_fs // self.data.sr
        f = torch.randn(n, self.data.ctx_frames + self.data.win * self.data.node_fs // self.data.sr, 66,
                        device=self.device)
        return x, f, (torch.randn(n, T, 192, device=self.device) if self.oracle else None)

    def try_batch(self, n):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x, f, cue = self.fake_batch(n)
        z = self.dac.encode(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.model.loss(z, z, f, cue)
        loss.backward()
        self.model.zero_grad(set_to_none=True)
        return torch.cuda.max_memory_allocated()

    def pick_batch(self, spec):
        eff = self.tr["effective_batch"]
        if spec != "auto":
            n = int(spec)
            return n, max(1, eff // n)
        free, _ = torch.cuda.mem_get_info()
        best = 4
        for n in (4, 8, 16, 24, 32):
            try:
                peak = self.try_batch(n)
            except torch.cuda.OutOfMemoryError:
                break
            if peak > 0.85 * free:
                break
            best = n
        torch.cuda.empty_cache()
        print(f"batch: micro {best}, accumulation {max(1, eff // best)} (free GPU {free / 2 ** 30:.1f} GiB)",
              flush=True)
        return best, max(1, eff // best)

    def write_static(self):
        run_cfg = copy.deepcopy(self.cfg)
        run_cfg["run"] = dict(run_id=self.run_id, batch=self.batch, accum=self.accum, params=self.params,
                              node_ckpt=self.meta["node_ckpt"], node_ckpt_sha256=self.meta["node_ckpt_sha256"],
                              dac="descript-audio-codec 16khz", dac_delay=int(self.dac.delay),
                              speech_encoder=self.cfg["model"].get("speech", "dac"))
        (self.dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
        torch.save(self.stats, self.dir / "latent_stats.pt")
        if not (self.dir / "environment.txt").exists():
            try:
                freeze = subprocess.run([str(ROOT / ".venv/bin/pip"), "freeze"], capture_output=True, text=True).stdout
            except Exception:
                freeze = ""
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            (self.dir / "environment.txt").write_text(
                f"python {platform.python_version()}\ntorch {torch.__version__} cuda {torch.version.cuda}\n"
                f"gpu {gpu}\nhost {platform.node()}\n\n{freeze}")

    # ------------------------------------------------------------ checkpoints
    def state(self):
        return dict(model=self.model.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(),
                    sched=self.sched.state_dict(), scaler=None, epoch=self.epoch, step=self.step, best=self.best,
                    rng=rng_state(), cfg=self.cfg, stats=self.stats, batch=self.batch, accum=self.accum,
                    split=dict(val=self.meta["val_trial_ids"], test=self.meta["test_trial_ids"],
                               n_listens=self.meta["n_listens"]),
                    frozen=dict(node_ckpt=self.meta["node_ckpt"], node_ckpt_sha256=self.meta["node_ckpt_sha256"],
                                node_digest=self.meta["node_digest"], dac_digest=self.dac_digest,
                                dac_delay=int(self.dac.delay)),
                    run_id=self.run_id)

    def weights(self):
        return dict(ema=self.ema.state_dict(), cfg=self.cfg, stats=self.stats, epoch=self.epoch, step=self.step,
                    best=self.best, run_id=self.run_id)

    def resume(self, how):
        path = None
        if how == "auto":
            path = self.dir / "last.pt" if (self.dir / "last.pt").exists() else None
        elif how not in (None, "none"):
            path = Path(how)
        if path is None:
            if (self.dir / "training_history.csv").exists():
                (self.dir / "training_history.csv").unlink()
            print(f"fresh run -> {self.dir}", flush=True)
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["cfg"]["model"] != self.cfg["model"] or ck["cfg"]["diffusion"] != self.cfg["diffusion"]:
            raise RuntimeError(f"{path}: model / diffusion config differs from the current one")
        self.model.load_state_dict(ck["model"])
        self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.epoch, self.step, self.best = ck["epoch"], ck["step"], ck["best"]
        set_rng_state(ck["rng"])
        print(f"resumed {path} at epoch {self.epoch}, step {self.step}, best {self.best}", flush=True)

    # ------------------------------------------------------------ validation
    def encode(self, b):
        return self.dac.encode(b["mix"].float()), self.dac.encode(b["target"].float())

    @torch.no_grad()
    def val_loss(self):
        g = torch.random.fork_rng(devices=[torch.cuda.current_device()])
        with g:
            torch.manual_seed(1234)
            losses = []
            for i in range(0, len(self.val_loss_ds), 16):
                b = to_dev(self.collate([self.val_loss_ds[j] for j in range(i, min(len(self.val_loss_ds), i + 16))]),
                           self.device)
                zm, zt = self.encode(b)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses.append(self.eval_model().loss(zm, zt, b["feats"], b.get("cue")).item() * len(b["mix"]))
        return sum(losses) / len(self.val_loss_ds)

    @torch.no_grad()
    def val_sample(self, steps=None):
        steps = steps or self.cfg["diffusion"]["num_inference_steps"]
        gen = torch.Generator(device=self.device).manual_seed(0)
        s, s_mix, sel = [], [], []
        for i in range(0, len(self.val_ds), 16):
            b = to_dev(self.collate([self.val_ds[j] for j in range(i, min(len(self.val_ds), i + 16))]), self.device)
            zm = self.dac.encode(b["mix"].float())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.eval_model().sample(zm, b["feats"], steps, b.get("cue"), generator=gen)
            y = self.dac.decode(z.float(), self.data.win)
            s.append(si_sdr_torch(y, b["target"]))
            s_mix.append(si_sdr_torch(b["mix"], b["target"]))
            sel.append((si_sdr_torch(y, b["target"]) > si_sdr_torch(y, b["other"])).float())
        s, s_mix, sel = torch.cat(s), torch.cat(s_mix), torch.cat(sel)
        return s.mean().item(), (s - s_mix).mean().item(), sel.mean().item()

    def eval_model(self):
        """EMA weights; the raw weights in --overfit runs (too few steps for a 0.999 EMA)."""
        if self.args.overfit:
            self.model.eval()
            return self.model
        return self.ema

    @staticmethod
    def collate(items):
        return {k: torch.stack([it[k] for it in items]) for k in items[0]}

    # ------------------------------------------------------------ training
    def loader(self):
        if self.args.overfit:
            return iter(DataLoader(self.train_ds, batch_size=self.batch, shuffle=True, drop_last=False,
                                   num_workers=0, collate_fn=self.collate))
        return iter(DataLoader(self.train_ds, batch_size=self.batch, num_workers=self.tr["num_workers"],
                               collate_fn=self.collate, pin_memory=True, persistent_workers=False))

    def next_batch(self):
        try:
            return next(self.it)
        except (StopIteration, AttributeError):
            self.it = self.loader()
            return next(self.it)

    @torch.no_grad()
    def ema_update(self):
        d = self.tr["ema_decay"] if self.step > self.tr["warmup_steps"] // 2 else 0.0
        for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
            pe.mul_(d).add_(pm.detach(), alpha=1 - d)

    def train_epoch(self):
        self.model.train()
        losses = []
        for _ in range(self.tr["steps_per_epoch"]):
            for _ in range(self.accum):
                b = to_dev(self.next_batch(), self.device)
                zm, zt = self.encode(b)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = self.model.loss(zm, zt, b["feats"], b.get("cue"))
                (loss / self.accum).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tr["gradient_clip_norm"])
            self.opt.step()
            self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            self.ema_update()
        return float(np.mean(losses))

    def log(self, row):
        path = self.dir / "training_history.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HIST_COLS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in HIST_COLS})

    def run(self):
        tr = self.tr
        stop_at = self.epoch + self.args.stop_after if self.args.stop_after else None
        while self.epoch < tr["epochs"]:
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            train_loss = self.train_epoch()
            self.epoch += 1
            row = dict(epoch=self.epoch, step=self.step, train_loss=train_loss, lr=self.sched.get_last_lr()[0],
                       batch=self.batch, accum=self.accum)
            row["val_loss"] = self.val_loss()
            if row["val_loss"] < self.best["val_loss"]:
                self.best["val_loss"] = row["val_loss"]
                atomic_save(self.weights(), self.dir / "best_val_loss.pt")
            if self.epoch % tr["val_every"] == 0 or self.epoch == tr["epochs"]:
                row["val_sisdr"], row["val_sisdri"], row["val_select"] = self.val_sample()
                if row["val_sisdri"] > self.best["val_sisdri"]:
                    self.best.update(val_sisdri=row["val_sisdri"], val_sisdr=row["val_sisdr"],
                                     val_select=row["val_select"], best_epoch=self.epoch)
                    atomic_save(self.weights(), self.dir / "best_sisdr.pt")
            row["sec"] = time.time() - t0
            row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            if param_digest(self.dac.dac) != self.dac_digest:
                raise RuntimeError("DAC parameters changed")
            self.log(row)
            atomic_save(self.state(), self.dir / "last.pt")
            if self.epoch % tr["periodic_every"] == 0:
                atomic_save(self.weights(), self.dir / f"epoch_{self.epoch:04d}.pt")
                old = sorted(self.dir.glob("epoch_*.pt"))[:-tr["keep_periodic"]]
                for p in old:
                    p.unlink()
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
            if self.epoch - self.best["best_epoch"] >= tr["early_stopping_patience"] and self.best["best_epoch"] > 0:
                print(f"early stop: no val SI-SDRi gain for {tr['early_stopping_patience']} epochs", flush=True)
                break
            if stop_at and self.epoch >= stop_at:
                print(f"stopping after {self.args.stop_after} epochs (--stop_after)", flush=True)
                break
        (self.dir / "DONE").write_text(json.dumps(self.best)) if self.epoch >= tr["epochs"] or \
            self.epoch - self.best["best_epoch"] >= tr["early_stopping_patience"] else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--cond", default=None)
    ap.add_argument("--speech", default=None, help="dac | w2v")
    ap.add_argument("--generator", default=None, help="ddim | drift | sde")
    ap.add_argument("--regularize", action="store_true", help="EEG-condition dropout/noise, weight decay 0.05")
    ap.add_argument("--init", default=None, help="checkpoint whose EMA weights initialise the model")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps_per_epoch", type=int, default=None)
    ap.add_argument("--batch_size", default=None)
    ap.add_argument("--stop_after", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    Trainer(args).run()


if __name__ == "__main__":
    main()
