"""Lean DASF: forward model (shared + attention kernels) inside a semi-Markov attention filter, with the frozen
NODE_V2 ear decoder as a second emission. Five unseen-mixture folds, same decisions as the 74.93 % reference.

Forward model (64 Hz, causal: EEG at t from speech at t - 0 .. 0.5 s):
  y(t)   = M_subj x(t)                      16 EEG components; M = W @ adapter_subj, rows unit-norm (no collapse)
  yhat_k = C * s_L + C * s_R + A * s_att(k) shared response to both talkers + extra response to the attended one,
                                            k in {L, R}; s_j = 1x1 projection of the 18 envelope/onset features
  ll_k(t) = -1/2 sum_c (y_c - yhat_k,c)^2 / sigma_c^2
Semi-Markov filter on a 0.25 s grid (16 frames per step), states L / R that must alternate:
  emission_k(step) = a * (+-z/2) + c * (+-1/2) + b * sum_frames ll_k,  z = frozen ear logit (frame mean)
  dwell prior: discrete gamma over 1 .. 240 steps, first / last segment censored (residual / survival terms)
  training loss = -log p(label-consistent paths) = log Z - log Z_labels (CRF over all segmentations)
Stage 1 (training mixtures): forward model + b + dwell, emissions from the forward model only,
                             loss = CRF NLL + 0.5 (1 - R^2) of the forward prediction under the true state.
Stage 2 (validation mixtures, everything else frozen): a, b, c, dwell for three variants
  dasf (ear + forward model) | ear_hsmm (ear only) | fm_hsmm (forward model only); + fm_hsmm with shuffled audio.
Decisions: causal filtered P(right) at the reference's update times (first at 2 s, then every 1 s).

Run from the project root:
  PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.dasf --smoke --device cpu
  PYTHONPATH=src .venv/bin/python -u -m src.direction_aad.dasf
"""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.NODE_V2 import config as NC
from src.NODE_V2.model import SubjectAdapter
from src.direction_aad import endpoint_switch, node_v2_trial
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import Windows
from src.direction_aad.node_endpoint_blend import summarize
from src.direction_aad.track_audio import N_FEAT
from src.direction_aad.track_head import EAR, UPDATES, arm, load_data

ROOT = Path(__file__).resolve().parents[2]
STEP = 16                                                   # frames per filter step (0.25 s at 64 Hz)
N_STEPS = 3840 // STEP                                      # 240
DECISION_STEPS = (endpoint_switch.ENDPOINTS // 2 + 1) // STEP - 1   # last complete step at each update
VARIANTS = ("dasf", "ear_hsmm", "fm_hsmm")
NEG = -1e4                                                  # disallowed state (finite: cumsums stay exact in fp64)


# ================================================================ forward model
class ForwardModel(nn.Module):
    def __init__(self, n_subjects, *, n_comp=16, n_speech=4, lags=32, adapter=True):
        super().__init__()
        self.lags = lags
        self.adapter = SubjectAdapter(n_subjects, NC.N_CH) if adapter else None
        self.proj = nn.Parameter(torch.randn(n_comp, NC.N_CH) / math.sqrt(NC.N_CH))
        self.speech = nn.Conv1d(N_FEAT, n_speech, 1)
        self.shared = nn.Conv1d(n_speech, n_comp, lags + 1)
        self.attn = nn.Conv1d(n_speech, n_comp, lags + 1, bias=False)
        nn.init.zeros_(self.attn.weight)
        self.log_sigma = nn.Parameter(torch.zeros(n_comp))

    def project(self, eeg, subjects):                       # eeg (B, 62, T128) scaled -> (B, C, T64)
        x = F.avg_pool1d(eeg, 2)
        m = self.proj[None].expand(len(eeg), -1, -1)
        if self.adapter is not None:
            m = torch.bmm(m, self.adapter.weight[subjects])
        m = m / m.norm(dim=2, keepdim=True)
        return torch.bmm(m, x)

    def predict(self, feats):                               # feats (B, 2, F, T) -> shared (B, C, T), att (B, 2, C, T)
        B, _, _, T = feats.shape
        sp = F.pad(self.speech(feats.reshape(B * 2, N_FEAT, T)), (self.lags, 0))
        shared = self.shared(sp).view(B, 2, -1, T).sum(1)
        att = self.attn(sp).view(B, 2, -1, T)
        return shared, att

    def frame_ll(self, y, shared, att):                     # -> (B, 2, T): log-likelihood under L / R attended
        inv = torch.exp(-2 * self.log_sigma)[None, :, None]
        ll = [-0.5 * (((y - shared - att[:, k]) ** 2) * inv).sum(1) for k in (0, 1)]
        return torch.stack(ll, 1)

    def r2_loss(self, y, shared, att, frame_lab):           # 1 - R^2 under the true state, labelled frames only
        known = (frame_lab >= 0)[:, None]
        pred = shared + torch.where((frame_lab == 1)[:, None], att[:, 1], att[:, 0])
        resid = ((y - pred) ** 2 * known).sum((0, 2))
        mean = (y * known).sum((0, 2), keepdim=True) / known.sum().clamp_min(1)
        total = (((y - mean.transpose(0, 1).reshape(1, -1, 1)) ** 2) * known).sum((0, 2))
        return (resid / total.clamp_min(1e-6)).mean()


# ================================================================ semi-Markov filter
class Dwell(nn.Module):
    """Discrete gamma dwell prior over 1 .. N_STEPS steps; mean initialised at ~11 s."""

    def __init__(self, mean_steps=44.0, shape=2.0):
        super().__init__()
        self.raw_k = nn.Parameter(torch.tensor(math.log(math.expm1(shape))))
        self.log_theta = nn.Parameter(torch.tensor(math.log(mean_steps / shape)))

    def forward(self, n):
        d = torch.arange(1, n + 1, dtype=torch.float64, device=self.raw_k.device)
        k = F.softplus(self.raw_k).double() + 1e-3
        logits = (k - 1) * d.log() - d / self.log_theta.exp().double()
        log_p = logits - torch.logsumexp(logits, 0)
        log_s = torch.flip(torch.logcumsumexp(torch.flip(log_p, [0]), 0), [0])          # P(D >= d)
        log_resid = log_s - torch.logsumexp(log_s, 0)                                  # left-censored residual
        return log_p, log_s, log_resid


def hsmm(emis, log_p, log_s, log_resid, *, filtered=False):
    """emis (B, T, 2) step log-emissions (fp64). Returns log Z (B,) and, if filtered, log P(state at t | <= t)."""
    B, T, _ = emis.shape
    cum = F.pad(emis.cumsum(1), (0, 0, 1, 0))                                          # (B, T + 1, 2)
    ends = [None]                                                                      # ends[t]: (B, 2)
    log_half = math.log(0.5)
    filt = []
    for t in range(1, T + 1):
        d = torch.arange(1, t + 1, device=emis.device)
        u = t - d                                                                      # segment starts
        seg = cum[:, t][:, None] - cum[:, u]                                           # (B, t, 2)
        if t > 1:
            prev = torch.stack(ends[1:t], 1).flip(-1)                                  # (B, t-1, 2): other state
            prev = prev.flip(1)                                                        # index by d: u = t - d
        first = (log_resid[t - 1] + log_half).expand(B, 1, 2)
        start = torch.cat([prev, first], 1) if t > 1 else first                        # (B, t, 2) ordered by d
        dur = torch.cat([log_p[:t - 1], log_p.new_zeros(1)])[:, None]                 # first segment: in `first`
        ends.append(torch.logsumexp(start + dur + seg, 1))
        if filtered or t == T:
            last = torch.cat([prev + log_s[:t - 1, None], (log_resid[t - 1] + log_half).expand(B, 1, 2)], 1) \
                if t > 1 else first
            open_seg = torch.logsumexp(last + seg, 1)                                  # segment ongoing at t
            if filtered:
                filt.append(open_seg - torch.logsumexp(open_seg, 1, keepdim=True))
    log_z = torch.logsumexp(open_seg, 1)
    return log_z, (torch.stack(filt, 1) if filtered else None)


def step_labels(frame_lab):                                 # (B, 3840) -> (B, 240): 0 / 1, -1 = unconstrained
    f = frame_lab.view(len(frame_lab), N_STEPS, STEP)
    pure = (f == f[..., :1]).all(-1) & (f[..., 0] >= 0)
    return torch.where(pure, f[..., 0], torch.full_like(f[..., 0], -1))


def crf_nll(emis, lab, dwell):
    log_p, log_s, log_resid = dwell(emis.shape[1])
    allowed = torch.ones_like(emis, dtype=torch.bool)
    allowed[..., 0] &= lab != 1
    allowed[..., 1] &= lab != 0
    log_z, _ = hsmm(emis, log_p, log_s, log_resid)
    log_zc, _ = hsmm(emis.masked_fill(~allowed, NEG), log_p, log_s, log_resid)
    return (log_z - log_zc).mean() / emis.shape[1]


# ================================================================ emissions
class Emission(nn.Module):
    """Combine per-step evidence: ear logit z (B, T), forward-model frame ll summed per step (B, T, 2)."""

    def __init__(self, use_ear=True, use_fm=True):
        super().__init__()
        self.use_ear, self.use_fm = use_ear, use_fm
        self.a = nn.Parameter(torch.tensor(1.0 if use_ear else 0.0))
        self.c = nn.Parameter(torch.tensor(0.0))
        self.log_b = nn.Parameter(torch.tensor(math.log(0.05)))
        self.dwell = Dwell()

    def forward(self, z, ll):
        sign = torch.tensor([-0.5, 0.5], dtype=torch.float64, device=z.device)
        e = torch.zeros(*z.shape, 2, dtype=torch.float64, device=z.device)
        if self.use_ear:
            e = e + (self.a.double() * z.double() + self.c.double())[..., None] * sign
        if self.use_fm:
            ll = ll - ll.mean(-1, keepdim=True)
            e = e + self.log_b.exp().double() * ll.double()
        return e


def step_sum(x):                                            # (B, 2, T64) -> (B, N_STEPS, 2)
    return x[..., :N_STEPS * STEP].reshape(*x.shape[:2], N_STEPS, STEP).sum(-1).transpose(1, 2)


# ================================================================ per-fold data
@torch.no_grad()
def ear_frame_logits(data, rows, scale, ear_ckpt, batch_size):
    device = scale.device
    node = node_v2_trial.NodeEarDecoder(len(data["subject_names"])).to(device).eval()
    node.load_state_dict(torch.load(ear_ckpt, map_location=device, weights_only=True)["model"])
    out = {}
    for ids in rows.split(batch_size):
        eeg = data["signals"][ids].to(device)
        lateral = node_v2_trial.cache_lateralization(eeg, scale, node.ear)
        logits = node(node_v2_trial.normalize(eeg, scale), lateral.float(), data["subject_ids"][ids].to(device))
        for i, row in enumerate(ids.tolist()):
            out[row] = logits[i].float().cpu()
    return out


def step_mean(z):                                           # (T64,) -> (N_STEPS,)
    return z[:N_STEPS * STEP].view(N_STEPS, STEP).mean(-1)


def fm_batch(model, data, ids, scale, mix_map=None):
    device = scale.device
    eeg = node_v2_trial.normalize(data["signals"][ids].to(device), scale)
    y = model.project(eeg, data["subject_ids"][ids].to(device))
    mix = data["mix_idx"][ids]
    if mix_map is not None:
        mix = torch.tensor([mix_map.get(int(m), int(m)) for m in mix])
    shared, att = model.predict(data["audio"][mix].to(device))
    return y, shared, att


# ================================================================ training
def train_stage1(model, emission, data, rows, scale, path, args):
    device = scale.device
    params = list(model.parameters()) + [emission.log_b] + list(emission.dwell.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    rng = torch.Generator().manual_seed(args.seed)
    best, best_epoch, history = math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        losses = []
        for ids in rows["train"][torch.randperm(len(rows["train"]), generator=rng)].split(args.batch_size):
            y, shared, att = fm_batch(model, data, ids, scale)
            frame_lab = data["labels"][ids].to(device)
            ll = step_sum(model.frame_ll(y, shared, att))
            nll = crf_nll(emission(torch.zeros(ll.shape[:2], device=device), ll), step_labels(frame_lab), emission.dwell)
            loss = nll + 0.5 * model.r2_loss(y, shared, att, frame_lab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss))
        val = evaluate_nll(model, emission, data, rows["val"], scale, args.batch_size)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_nll=val))
        improved = val < best
        if improved:
            best, best_epoch = val, epoch
            torch.save(dict(model=model.state_dict(), emission=emission.state_dict(), epoch=epoch), path)
        print(f"{path.parent.name} epoch {epoch:02d} | train {np.mean(losses):.5f} | val nll/step {val:.5f} | "
              f"b {emission.log_b.exp().item():.4f} | {time.monotonic() - t0:.1f}s" + (" | best" if improved else ""),
              flush=True)
        if epoch - best_epoch >= args.patience:
            break
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    emission.load_state_dict(state["emission"])
    return dict(best_epoch=best_epoch, best_val_nll=best, history=history)


@torch.no_grad()
def evaluate_nll(model, emission, data, ids_all, scale, batch_size):
    model.eval()
    out = []
    for ids in ids_all.split(batch_size):
        y, shared, att = fm_batch(model, data, ids, scale)
        ll = step_sum(model.frame_ll(y, shared, att))
        lab = step_labels(data["labels"][ids].to(scale.device))
        out.append(float(crf_nll(emission(torch.zeros(ll.shape[:2], device=ll.device), ll), lab, emission.dwell)) * len(ids))
    return sum(out) / len(ids_all)


@torch.no_grad()
def step_features(model, data, rows, scale, ear, batch_size, mix_map=None):
    """Frozen per-step evidence for a set of rows: z (N, T), ll (N, T, 2)."""
    model.eval()
    z, ll = [], []
    for ids in rows.split(batch_size):
        y, shared, att = fm_batch(model, data, ids, scale, mix_map)
        ll.append(step_sum(model.frame_ll(y, shared, att)).cpu())
        z.append(torch.stack([step_mean(ear[row]) for row in ids.tolist()]))
    return torch.cat(z), torch.cat(ll)


def fit_stage2(variant, stage1_emission, z, ll, lab, device, iters):
    em = Emission(use_ear=variant != "fm_hsmm", use_fm=variant != "ear_hsmm").to(device)
    em.dwell.load_state_dict(stage1_emission.dwell.state_dict())
    em.log_b.data.copy_(stage1_emission.log_b.data)
    opt = torch.optim.Adam(em.parameters(), lr=0.05)
    z, ll, lab = z.to(device), ll.to(device), lab.to(device)
    for _ in range(iters):
        loss = crf_nll(em(z, ll), lab, em.dwell)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    k = F.softplus(em.dwell.raw_k).item() + 1e-3
    return em, dict(a=em.a.item(), c=em.c.item(), b=em.log_b.exp().item(), dwell_shape=k,
                    dwell_mean_s=k * em.dwell.log_theta.exp().item() * STEP / 64, val_nll=float(loss))


@torch.no_grad()
def decide(em, z, ll, device, batch=64):
    out = []
    for i in range(0, len(z), batch):
        log_p, log_s, log_resid = em.dwell(N_STEPS)
        _, filt = hsmm(em(z[i:i + batch].to(device), ll[i:i + batch].to(device)), log_p, log_s, log_resid,
                       filtered=True)
        out.append(filt[:, DECISION_STEPS, 1].exp().cpu().numpy())
    return np.concatenate(out)                                # (N, UPDATES) P(right)


# ================================================================ one fold
def run_fold(folder, fold_dir, ear_dir, fold, data, targets, args):
    device = torch.device(args.device)
    scale = torch.from_numpy(np.load(fold_dir / "channel_scales.npy")).to(device)
    rows = {split: torch.from_numpy(ids) for split, ids in fold.items()}
    test = fold["test"]
    labels = targets.direction[test]
    known = labels >= 0
    test_rows = test[:, None] * UPDATES + np.arange(UPDATES)
    torch.manual_seed(args.seed)
    model = ForwardModel(len(data["subject_names"]), adapter=not args.no_adapter).to(device)
    emission = Emission(use_ear=False).to(device)
    ckpt = folder / "dasf.pt"
    fit_path = folder / "fit.json"
    if fit_path.is_file():
        fit = json.loads(fit_path.read_text())
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        emission.load_state_dict(state["emission"])
    else:
        fit = train_stage1(model, emission, data, rows, scale, ckpt, args)
        write_json(fit_path, fit)

    ear = ear_frame_logits(data, torch.cat([rows["val"], rows["test"]]), scale, ear_dir / "ear.pt", args.batch_size)
    zv, llv = step_features(model, data, rows["val"], scale, ear, args.batch_size)
    zt, llt = step_features(model, data, rows["test"], scale, ear, args.batch_size)
    test_mixes = sorted({int(data["mix_idx"][i]) for i in test})
    shuffle = {m: test_mixes[(j + 1) % len(test_mixes)] for j, m in enumerate(test_mixes)}
    _, lls = step_features(model, data, rows["test"], scale, ear, args.batch_size, mix_map=shuffle)
    labv = step_labels(data["labels"][rows["val"]])

    stored = json.loads((ear_dir / "results.json").read_text())["models"][EAR]
    if args.smoke:
        from src.direction_aad.node_endpoint_blend import pool_to_endpoints
        pooled = pool_to_endpoints(torch.stack([ear[r] for r in test.tolist()]), 0.5).numpy()
        stored = arm(pooled >= 0, test, targets, labels, known, test_rows)
    else:
        np.testing.assert_array_equal(stored["test_rows"], test_rows[known])
    models = {EAR: stored}
    fit["stage2"] = {}
    for variant in VARIANTS:
        em, info = fit_stage2(variant, emission, zv, llv, labv, device, args.stage2_iters)
        fit["stage2"][variant] = info
        p_right = decide(em, zt, llt, device)
        models[variant] = arm(p_right >= 0.5, test, targets, labels, known, test_rows)
        if variant == "fm_hsmm":
            models["fm_hsmm_shuffled_audio"] = arm(decide(em, zt, lls, device) >= 0.5, test, targets, labels, known,
                                                   test_rows)
        print(f"{folder.name} {variant}: {info}", flush=True)
    fit["trainable_parameters"] = sum(p.numel() for p in model.parameters())
    return dict(models=models, fit=fit)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grouped", type=Path, default=ROOT / "results/direction_aad/grouped_5fold_seed42")
    p.add_argument("--ear", type=Path, default=ROOT / "results/direction_aad/node_v2_unseen_mixtures_5fold_seed42")
    p.add_argument("--out", type=Path, default=ROOT / "results/direction_aad/dasf_5fold_seed42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--stage2-iters", type=int, default=300)
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--folds", type=int, nargs="*")
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true", help="fold 1, subjects S1-S3, 2 epochs, 30 stage-2 steps")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available; use --device cpu for a smoke test")
    if args.smoke:
        args.epochs, args.folds, args.stage2_iters = 2, [1], 30
        args.out = args.out.with_name(args.out.name + "_smoke")
    torch.set_num_threads(4)
    started = time.monotonic()
    group_folds = json.loads((args.grouped / "manifest.json").read_text())["folds"]
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("folds", "device")}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(settings=settings, folds=group_folds, step_frames=STEP, variants=VARIANTS, paired_baseline=EAR)
    path = args.out / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        p.error(f"{args.out} contains a run with different settings")
    write_json(path, manifest)

    recordings, subjects, mixtures, data = load_data(SimpleNamespace(device=args.device, gpu_signals=False))
    targets = endpoint_switch.make_targets(recordings)
    windows = Windows(np.empty((targets.direction.size, 0, 0)), targets.direction.ravel(),
                      np.repeat(subjects, UPDATES), np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    results = []
    for i, groups in enumerate(group_folds, 1):
        if args.folds and i not in args.folds:
            continue
        fold = {split: np.flatnonzero(np.isin(mixtures, ids)) for split, ids in groups.items()}
        if args.smoke:
            fold = {split: ids[np.isin(subjects[ids], ["S1", "S2", "S3"])] for split, ids in fold.items()}
        folder = args.out / f"fold_{i:02d}"
        folder.mkdir(exist_ok=True)
        report = folder / "results.json"
        if report.is_file():
            output = json.loads(report.read_text())
        else:
            print(f"{folder.name}: {len(fold['train'])} train / {len(fold['val'])} val / {len(fold['test'])} test",
                  flush=True)
            output = run_fold(folder, args.grouped / folder.name, args.ear / folder.name, fold, data, targets, args)
            write_json(report, output)
        results.append(output["models"])
        names = list(output["models"])
        vs_ear, n, n_2s = summarize(results, windows, targets, names, paired_baseline=EAR)
        vs_hsmm, _, _ = summarize(results, windows, targets, names, paired_baseline="ear_hsmm")
        for name in names:
            key = "paired_vs_ear_hsmm_ci"
            vs_ear[name][key] = vs_hsmm[name].get(key)
            vs_ear[name]["two_second_cadence"][key] = vs_hsmm[name]["two_second_cadence"].get(key)
        write_json(args.out / "summary.json", dict(completed_folds=len(results), n_test=n, n_test_2s=n_2s,
                                                   models=vs_ear, elapsed_seconds=time.monotonic() - started))
        print(f"{len(results)} folds | " + " | ".join(
            f"{m} {s['two_second_cadence']['mean_subject_accuracy']:.2%}" for m, s in vs_ear.items()), flush=True)
    print(f"Done in {(time.monotonic() - started) / 60:.1f} min | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
