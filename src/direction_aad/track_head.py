"""Speech-tracking head next to the NODE_V2 ear decoder (option A), on the five unseen-mixture folds.

EEG side:    scaled EEG -> participant adapter (optional) -> 64 Hz -> 62->W spatial filters -> depthwise conv over
             EEG lags 0..D -> (size S: two pointwise residual blocks) -> K components r_k(t), one per speech frame t
             (frame t uses EEG frames t..t+D, so a decision at time T scores speech up to T - D).
Speech side: per ear stream, the same small conv tower on 18 envelope/onset features -> K components s_k(t).
Score:       per window, sum_k softmax-free weights w_k * Pearson(r_k, s_k) for each stream separately; the
             per-window difference right - left is the tracking evidence (the head cannot use stream order).
Loss:        dpcc    = logistic(attended - unattended)  + 0.1 InfoNCE vs both streams shifted 6 s
                       + 0.05 (1 - Pearson(envelope readout, attended broadband envelope))
             infonce = NODE_V2's old matcher loss (attended vs unattended + both shifted), for the ablation.

Baselines on the same folds: subject-independent and subject-specific ridge backward models (EEG lags 0..0.5 s
-> broadband envelope), ridge strength picked on validation. Evaluation: 2/4/8 s windows, attention segments,
continuous decisions at the ear decoder's 31,506 timestamps, fusion with the half-second ear score
(one global logistic fit on validation), controls (shuffle, mirror, frontal zeroed, stream swap).

Run from the project root:
  .venv/bin/python -m src.direction_aad.track_audio          # once
  .venv/bin/python -m src.direction_aad.track_head --smoke --device cpu
  .venv/bin/python -u -m src.direction_aad.track_head --out results/direction_aad/track_head_5fold_seed42
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F

from src.Encoder_NODE.config import CACHE_DIR
from src.NODE_V2 import config as NC
from src.NODE_V2.model import ChanNorm, SubjectAdapter
from src.direction_aad import endpoint_switch, node_v2_trial
from src.direction_aad.benchmark import write_json
from src.direction_aad.data import Windows
from src.direction_aad.node_endpoint_blend import pool_to_endpoints, summarize
from src.direction_aad.sampling_experiment import load_trials
from src.direction_aad.track_audio import N_FEAT, OUT as AUDIO_CACHE

ROOT = Path(__file__).resolve().parents[2]
FS = 64
CROP = 12 * FS
UPDATES = len(endpoint_switch.STARTS)
END_FRAMES = endpoint_switch.ENDPOINTS // 2            # last complete 64 Hz EEG frame at each decision
EVAL_WINDOWS = (2 * FS, 4 * FS, 8 * FS)
TRAIN_WINDOWS = ((2 * FS, FS // 2), (4 * FS, FS))      # (window, hop) in frames
MIN_PURITY = 0.8
SINCE_SWITCH = (2 * FS, 20 * FS)                        # min / max window after the last ear flip
EAR = "node_half_second"
RIDGE_LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


# ================================================================ model
class Pointwise(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(ChanNorm(w), nn.Conv1d(w, 2 * w, 1), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(2 * w, w, 1))

    def forward(self, x):
        return x + self.net(x)


class SpeechTower(nn.Module):
    def __init__(self, k, d=16, dilations=(1, 2)):
        super().__init__()
        self.inp = nn.Conv1d(N_FEAT, d, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * dl, dilation=dl), nn.GELU())
                                    for dl in dilations)
        self.out = nn.Conv1d(d, k, 1)

    def forward(self, x):                                   # (..., N_FEAT, T) -> (..., k, T)
        lead, T = x.shape[:-2], x.shape[-1]
        h = self.inp(x.reshape(-1, N_FEAT, T))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h).view(*lead, -1, T)


class TemporalBlock(nn.Module):
    """Valid (unpadded) full conv + residual cropped to the same start: output frame i still reads EEG i .. i + span."""

    def __init__(self, w, kernel, dilation):
        super().__init__()
        self.span = (kernel - 1) * dilation
        self.net = nn.Sequential(ChanNorm(w), nn.Conv1d(w, w, kernel, dilation=dilation), nn.GELU(), nn.Dropout(0.1))

    def forward(self, x):
        return x[..., :x.shape[-1] - self.span] + self.net(x)


XL_BLOCKS = ((9, 1), (9, 1), (9, 2))                         # spans 8 + 8 + 16 = 32 frames = 0.5 s


class TrackHead(nn.Module):
    def __init__(self, n_subjects, *, adapter=True, size="L", k=8, delay_s=0.5):
        super().__init__()
        width = {"L": 16, "S": 32, "XL": 64}[size]
        self.lags = int(round(delay_s * FS))
        self.adapter = SubjectAdapter(n_subjects, NC.N_CH) if adapter else None
        self.spatial = nn.Conv1d(NC.N_CH, width, 1)
        if size == "XL":
            if sum((kk - 1) * d for kk, d in XL_BLOCKS) != self.lags:
                raise ValueError("size XL is built for a 0.5 s EEG window (--delay 0.5)")
            self.temporal = nn.Sequential(*(TemporalBlock(width, kk, d) for kk, d in XL_BLOCKS))
        else:
            self.temporal = nn.Conv1d(width, width, self.lags + 1, groups=width)
        self.mix = nn.Sequential(*(Pointwise(width) for _ in range({"L": 0, "S": 2, "XL": 2}[size])))
        self.eeg_out = nn.Conv1d(width, k, 1)
        self.speech = SpeechTower(k, d=64, dilations=(1, 2, 4, 8)) if size == "XL" else SpeechTower(k)
        self.comp_logits = nn.Parameter(torch.zeros(k))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.env = nn.Conv1d(k, 1, 1)

    def eeg(self, x, subjects):                             # x (B, 62, T128) scaled -> (B, k, T64 - lags)
        x = F.avg_pool1d(x, 2)
        if self.adapter is not None:
            x = self.adapter(x, subjects)
        return self.eeg_out(self.mix(self.temporal(self.spatial(x))))

    def weights(self):
        w = F.softplus(self.comp_logits)
        return w / w.sum()

    def scale(self):
        return self.log_scale.exp().clamp(1.0, 100.0)


# ================================================================ correlation helpers
def windowed_pearson(r, s, win, hop):
    """r (B, 1, k, T), s (B, S, k, T) -> (B, S, k, n) Pearson per component on avg-pool windows."""
    r = r.expand_as(s)
    shape = s.shape

    def pool(x):
        return F.avg_pool1d(x.reshape(-1, 1, shape[-1]), win, hop).view(*shape[:-1], -1)

    mr, ms = pool(r), pool(s)
    cov = pool(r * s) - mr * ms
    vr = (pool(r * r) - mr * mr).clamp_min(1e-6)
    vs = (pool(s * s) - ms * ms).clamp_min(1e-6)
    return cov / (vr * vs).sqrt()


def window_labels(lab, win, hop):
    p0 = F.avg_pool1d((lab == 0).float()[:, None], win, hop)[:, 0]
    p1 = F.avg_pool1d((lab == 1).float()[:, None], win, hop)[:, 0]
    return (p1 > p0).long(), torch.maximum(p0, p1)


def span_scores(r, s, w, starts, ends):
    """Weighted Pearson score of each stream on frames [start, end]. r (k, T), s (2, k, T) -> (2, n)."""
    starts = torch.as_tensor(starts, dtype=torch.long)
    ends = torch.as_tensor(ends, dtype=torch.long)

    def csum(x):
        return F.pad(torch.cumsum(x.double(), -1), (1, 0))

    def total(c):
        return c[..., ends + 1] - c[..., starts]

    n = (ends - starts + 1).double()
    r, s = r.cpu(), s.cpu()
    mr, ms = total(csum(r)) / n, total(csum(s)) / n
    cov = total(csum(r[None] * s)) / n - mr[None] * ms
    vr = (total(csum(r * r)) / n - mr * mr).clamp_min(1e-12)
    vs = (total(csum(s * s)) / n - ms * ms).clamp_min(1e-12)
    rho = cov / (vr[None] * vs).sqrt()
    return (rho * w.double().cpu()[None, :, None]).sum(1).float()


# ================================================================ training
def batch_loss(model, eeg, subjects, feats, lab, kind):
    r = model.eeg(eeg, subjects)                            # (B, k, T)
    T = r.shape[-1]
    s_full = model.speech(feats)                            # (B, 2, k, CROP)
    s = s_full[..., :T]
    shifted = torch.roll(s_full, CROP // 2, -1)[..., :T]
    lab = lab[:, :T]
    w, scale = model.weights(), model.scale()
    total, correct, count = 0.0, 0, 0
    for win, hop in TRAIN_WINDOWS:
        sc = (windowed_pearson(r[:, None], s, win, hop) * w[None, None, :, None]).sum(2)          # (B, 2, n)
        sh = (windowed_pearson(r[:, None], shifted, win, hop) * w[None, None, :, None]).sum(2)
        wl, pur = window_labels(lab, win, hop)
        valid = pur >= MIN_PURITY
        if not valid.any():
            continue
        att = sc.gather(1, wl[:, None])[:, 0][valid]
        un = sc.gather(1, (1 - wl)[:, None])[:, 0][valid]
        sh0, sh1 = sh[:, 0][valid], sh[:, 1][valid]
        target = torch.zeros(len(att), dtype=torch.long, device=att.device)
        if kind == "dpcc":
            main = F.softplus(-scale * (att - un)).mean()
            mm = F.cross_entropy(torch.stack([att, sh0, sh1], -1) * scale, target)
            env = windowed_pearson(model.env(r)[:, None], feats[:, :, None, 0, :T], win, hop)[:, :, 0]  # (B, 2, n)
            anchor = (1 - env.gather(1, wl[:, None])[:, 0][valid]).mean()
            loss = main + 0.1 * mm + 0.05 * anchor
        else:
            loss = F.cross_entropy(torch.stack([att, un, sh0, sh1], -1) * scale, target)
        total = total + loss
        correct += int((att > un).sum())
        count += len(att)
    return total, correct, count


def train_head(model, data, rows, scale, path, args):
    storage = data["signals"].device
    device = scale.device
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    frame_offsets = torch.arange(CROP)
    sample_offsets = torch.arange(2 * CROP)
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        order = rows["train"][torch.randperm(len(rows["train"]), generator=rng)]
        losses, correct, count = [], 0, 0
        for ids in order.split(args.batch_size):
            offset = torch.randint(0, data["labels"].shape[1] - CROP + 1, (len(ids), 1), generator=rng)
            frames = offset + frame_offsets
            samples = (2 * offset + sample_offsets).to(storage)
            eeg = node_v2_trial.normalize(data["signals"][ids[:, None].to(storage), samples].to(device), scale)
            audio = data["audio"][data["mix_idx"][ids]]                                  # (B, 2, F, 3840)
            feats = torch.gather(audio, 3, frames[:, None, None, :].expand(-1, 2, N_FEAT, -1)).to(device)
            lab = data["labels"][ids[:, None], frames].to(device)
            loss, c, n = batch_loss(model, eeg, data["subject_ids"][ids].to(device), feats, lab, args.loss)
            if n == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss))
            correct, count = correct + c, count + n
        r_val = reconstruct(model, data, rows["val"], scale, args.eval_batch_size)
        s_val = speech_embeddings(model, data)
        val = window_summary([window_counts(r_val, s_val, model.weights().detach(), rows["val"], data,
                                            windows=(4 * FS,))])[str(4 * FS)]
        value = val["balanced_accuracy"]
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), train_window_acc=correct / max(count, 1),
                            val_4s=val))
        improved = value > best
        if improved:
            best, best_epoch = value, epoch
            tmp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch), tmp)
            tmp.replace(path)
        print(f"{path.parent.name} epoch {epoch:02d} | loss {np.mean(losses):.4f} | train win {correct / max(count, 1):.2%}"
              f" | val 4 s balanced {value:.2%} | {time.monotonic() - start:.1f}s" + (" | best" if improved else ""),
              flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return dict(best_epoch=best_epoch, best_val_4s_balanced=best, history=history)


# ================================================================ inference
@torch.no_grad()
def reconstruct(model, data, rows, scale, batch_size, transform=None):
    """EEG components for whole trials: {row: (k, T')} on CPU."""
    model.eval()
    out = {}
    storage = data["signals"].device
    for ids in rows.split(batch_size):
        eeg = data["signals"][ids.to(storage)].to(scale.device)
        if transform is not None:
            eeg = transform(eeg)
        r = model.eeg(node_v2_trial.normalize(eeg, scale), data["subject_ids"][ids].to(scale.device))
        for i, row in enumerate(ids.tolist()):
            out[row] = r[i].float().cpu()
    return out


@torch.no_grad()
def speech_embeddings(model, data):
    model.eval()
    return model.speech(data["audio"].to(next(model.parameters()).device)).float().cpu()   # (M, 2, k, 3840)


def stream_for(s_all, data, row, *, mix_map=None, swap=False):
    m = int(data["mix_idx"][row])
    s = s_all[mix_map.get(m, m) if mix_map else m]
    return s.flip(0) if swap else s


def window_counts(r_by_row, s_all, w, rows, data, *, windows=EVAL_WINDOWS, mix_map=None, swap=False):
    """Non-overlapping windows with purity >= 0.8: counts[win][subject|label|gender] = [n, correct]."""
    counts = {str(win): defaultdict(lambda: [0, 0]) for win in windows}
    for row in rows.tolist():
        r = r_by_row[row]
        T = r.shape[-1]
        s = stream_for(s_all, data, row, mix_map=mix_map, swap=swap)[..., :T]
        lab = data["labels"][row, :T].numpy()
        for win in windows:
            starts = np.arange(0, T - win + 1, win)
            if not len(starts):
                continue
            seg = lab[starts[:, None] + np.arange(win)]
            p0, p1 = (seg == 0).mean(1), (seg == 1).mean(1)
            keep = np.maximum(p0, p1) >= MIN_PURITY
            if not keep.any():
                continue
            starts, label = starts[keep], (p1 > p0)[keep].astype(int)
            sc = span_scores(r, s, w, starts, starts + win - 1).numpy()
            correct = sc[label, np.arange(len(label))] > sc[1 - label, np.arange(len(label))]
            for lb, ok in zip(label, correct):
                key = f"{data['subjects'][row]}|{lb}|{data['attended_gender'][row][lb]}"
                counts[str(win)][key][0] += 1
                counts[str(win)][key][1] += int(ok)
    return {win: dict(c) for win, c in counts.items()}


def segment_counts(r_by_row, s_all, w, rows, data):
    """One decision per true attention segment (>= 2 s), from the whole segment: oracle boundaries."""
    counts = defaultdict(lambda: [0, 0])
    for row in rows.tolist():
        r = r_by_row[row]
        T = r.shape[-1]
        s = stream_for(s_all, data, row)[..., :T]
        for start, end, side in data["segments"][row]:
            a, b = start // 2, min(end // 2, T)
            if b - a < 2 * FS:
                continue
            sc = span_scores(r, s, w, [a], [b - 1])[:, 0]
            key = f"{data['subjects'][row]}|{side}|{data['attended_gender'][row][side]}"
            counts[key][0] += 1
            counts[key][1] += int(sc[side] > sc[1 - side])
    return dict(counts)


def window_summary(fold_counts):
    """Merge counts over folds -> accuracy, balanced accuracy, recalls, mean participant accuracy, gender."""
    merged = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for counts in fold_counts:
        for win, table in counts.items():
            for key, (n, c) in table.items():
                merged[win][key][0] += n
                merged[win][key][1] += c
    out = {}
    for win, table in merged.items():
        def acc(pred):
            n = sum(v[0] for k, v in table.items() if pred(k.split("|")))
            c = sum(v[1] for k, v in table.items() if pred(k.split("|")))
            return c / n if n else None
        subjects = sorted({k.split("|")[0] for k in table})
        left, right = acc(lambda k: k[1] == "0"), acc(lambda k: k[1] == "1")
        per_subject = [acc(lambda k, s=s: k[0] == s) for s in subjects]
        out[win] = dict(n=sum(v[0] for v in table.values()), accuracy=acc(lambda k: True),
                        balanced_accuracy=(left + right) / 2 if None not in (left, right) else None,
                        recall_left=left, recall_right=right,
                        mean_participant_accuracy=float(np.mean([a for a in per_subject if a is not None])),
                        attended_male=acc(lambda k: k[2] == "male"), attended_female=acc(lambda k: k[2] == "female"))
    return out


def update_scores(r_by_row, s_all, w, rows, lags, *, ear_pred=None):
    """Tracking evidence (right - left) at every decision. Default: trailing 2 s of speech up to T - D.
    With ear_pred: from 1 s before the last flip of the ear decision, clamped to 2..20 s."""
    out = np.zeros((len(rows), UPDATES), dtype=np.float32)
    ends = END_FRAMES - lags
    for i, row in enumerate(rows.tolist()):
        r = r_by_row[row]
        s = s_all[row]
        if ear_pred is None:
            starts = np.maximum(ends - 2 * FS + 1, 0)
        else:
            pred = ear_pred[i]
            flips = np.r_[0, np.flatnonzero(pred[1:] != pred[:-1]) + 1]
            last = flips[np.searchsorted(flips, np.arange(UPDATES), side="right") - 1]
            starts = ends[last] - FS
            starts = np.clip(starts, ends - SINCE_SWITCH[1] + 1, ends - SINCE_SWITCH[0] + 1)
            starts = np.maximum(starts, 0)
        sc = span_scores(r, s[..., :r.shape[-1]], w, starts, ends).numpy()
        out[i] = sc[1] - sc[0]
    return out


# ================================================================ ridge baseline
def lagged(eeg64, lags):                                    # (62, T) -> (T - lags, 62 (lags + 1))
    x = eeg64.unfold(1, lags + 1, 1).permute(1, 0, 2).reshape(eeg64.shape[1] - lags, -1)
    return x - x.mean(0, keepdim=True)


@torch.no_grad()
def ridge_baseline(data, rows, scale, lags, batch_size, device):
    """Subject-independent and subject-specific backward models -> {name: (r_by_row for test, s_all, info)}."""
    dim = NC.N_CH * (lags + 1)
    storage = data["signals"].device
    names = list(data["subject_names"])
    xtx = torch.zeros((len(names), dim, dim), dtype=torch.float64, device=device)
    xty = torch.zeros((len(names), dim), dtype=torch.float64, device=device)

    def batches(ids, transform=None):
        for chunk in ids.split(batch_size):
            eeg = data["signals"][chunk.to(storage)].to(device)
            if transform is not None:
                eeg = transform(eeg)
            eeg64 = F.avg_pool1d(node_v2_trial.normalize(eeg, scale), 2)
            for j, row in enumerate(chunk.tolist()):
                yield row, lagged(eeg64[j], lags)

    for row, x in batches(rows["train"]):
        lab = data["labels"][row, :x.shape[0]].to(device)
        known = lab >= 0
        env = data["audio"][data["mix_idx"][row], :, 0, :x.shape[0]].to(device)      # (2, T)
        y = torch.where(lab == 1, env[1], env[0])[known].double()
        y = y - y.mean()
        xk = x[known].double()
        subj = data["subject_ids"][row]
        xtx[subj] += xk.T @ xk
        xty[subj] += xk.T @ y

    eye = torch.eye(dim, dtype=torch.float64, device=device)

    def solve(a, b):
        return torch.stack([torch.linalg.solve(a + lam * a.diagonal().mean() * eye, b) for lam in RIDGE_LAMBDAS], 1)

    shared = solve(xtx.sum(0), xty.sum(0))
    weights = {"ridge_si": shared.float(),                                                           # (dim, L)
               "ridge_subject": torch.stack([solve(xtx[i], xty[i]) if xtx[i].diagonal().sum() > 0 else shared
                                             for i in range(len(names))]).float()}                   # (S, dim, L)
    s_all = data["audio"][:, :, 0:1].float()                                                         # (M, 2, 1, T)
    one = torch.ones(1)

    def recon(ids, transform=None):
        out = {name: {} for name in weights}
        for row, x in batches(ids, transform):
            out["ridge_si"][row] = (x @ weights["ridge_si"]).T.cpu()                                # (L, T')
            out["ridge_subject"][row] = (x @ weights["ridge_subject"][data["subject_ids"][row]]).T.cpu()
        return out

    val = recon(rows["val"])
    result = {}
    for name in weights:
        scores = []
        for li in range(len(RIDGE_LAMBDAS)):
            r = {row: v[li:li + 1] for row, v in val[name].items()}
            stats = window_summary([window_counts(r, s_all, one, rows["val"], data, windows=(4 * FS,))])[str(4 * FS)]
            scores.append(stats["balanced_accuracy"])
        best = int(np.argmax(scores))
        result[name] = dict(lambda_index=best, lam=RIDGE_LAMBDAS[best], val_4s_balanced=scores)
    test = {cond: recon(rows["test"], fn) for cond, fn in
            (("normal", None), ("mirror", lambda e: e[..., NC.MIRROR_PERM]))}
    val_best = {name: {row: v[result[name]["lambda_index"]:][:1] for row, v in val[name].items()} for name in weights}
    for name in weights:
        li = result[name]["lambda_index"]
        result[name]["test"] = {cond: {row: v[li:li + 1] for row, v in test[cond][name].items()} for cond in test}
        result[name]["val"] = val_best[name]
    return result, s_all


# ================================================================ ear decoder replay
@torch.no_grad()
def ear_logits(data, rows, scale, ear_ckpt, batch_size):
    device = scale.device
    node = node_v2_trial.NodeEarDecoder(len(data["subject_names"])).to(device).eval()
    node.load_state_dict(torch.load(ear_ckpt, map_location=device, weights_only=True)["model"])
    storage = data["signals"].device
    out = []
    for ids in rows.split(batch_size):
        eeg = data["signals"][ids.to(storage)].to(device)
        lateral = node_v2_trial.cache_lateralization(eeg, scale, node.ear)
        logits = node(node_v2_trial.normalize(eeg, scale), lateral.float(), data["subject_ids"][ids].to(device))
        out.append(pool_to_endpoints(logits, 0.5).cpu().numpy())
    return np.concatenate(out)


def arm(pred, test, targets, labels, known, test_rows):
    events = [targets.events[i] for i in test]
    return dict(test_rows=test_rows[known].tolist(), predictions=pred[known].astype(bool).tolist(),
                events={str(step): endpoint_switch.event_counts(pred, labels, events, step) for step in (1, 2)})


def fit_fusion(ear_val, track_val, labels_val):
    known = labels_val >= 0
    x = np.stack([ear_val[known], track_val[known]], 1)
    mu, sd = x.mean(0), x.std(0) + 1e-8
    clf = LogisticRegression(C=1.0).fit((x - mu) / sd, labels_val[known])
    return dict(mu=mu.tolist(), sd=sd.tolist(), coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))


def apply_fusion(fit, ear, track):
    x = (np.stack([ear, track], -1) - np.array(fit["mu"])) / np.array(fit["sd"])
    return x @ np.array(fit["coef"]) + fit["intercept"] >= 0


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
    model = TrackHead(len(data["subject_names"]), adapter=not args.no_adapter, size=args.size, k=args.k,
                      delay_s=args.delay).to(device)
    ckpt = folder / "track.pt"
    fit_path = folder / "fit.json"
    if fit_path.is_file():
        fit = json.loads(fit_path.read_text())
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["model"])
    else:
        fit = train_head(model, data, rows, scale, ckpt, args)
        write_json(fit_path, fit)
    fit["trainable_parameters"] = sum(p.numel() for p in model.parameters())
    fit["parameters_without_adapter"] = fit["trainable_parameters"] - (
        model.adapter.weight.numel() if model.adapter is not None else 0)
    w = model.weights().detach().cpu()
    fit["component_weights"] = w.tolist()
    s_all = speech_embeddings(model, data)
    lags = model.lags

    # --- windows and controls
    windows = {}
    perm = NC.MIRROR_PERM
    test_mixes = sorted({int(data["mix_idx"][i]) for i in test})
    shuffle = {m: test_mixes[(j + 1) % len(test_mixes)] for j, m in enumerate(test_mixes)}
    r_test = reconstruct(model, data, rows["test"], scale, args.eval_batch_size)
    windows["track"] = dict(
        normal=window_counts(r_test, s_all, w, rows["test"], data),
        swap=window_counts(r_test, s_all, w, rows["test"], data, swap=True),
        shuffle=window_counts(r_test, s_all, w, rows["test"], data, mix_map=shuffle),
        mirror=window_counts(reconstruct(model, data, rows["test"], scale, args.eval_batch_size,
                                         lambda e: e[..., perm]), s_all, w, rows["test"], data),
        frontal=window_counts(reconstruct(model, data, rows["test"], scale, args.eval_batch_size,
                                          lambda e: e.index_fill(2, torch.tensor(NC.FRONTAL_IDX, device=e.device), 0)),
                              s_all, w, rows["test"], data))
    segments = {"track": segment_counts(r_test, s_all, w, rows["test"], data)}

    ridge, s_env = ({}, None) if args.skip_ridge else ridge_baseline(data, rows, scale, lags, args.eval_batch_size, device)
    one = torch.ones(1)
    for name, res in ridge.items():
        windows[name] = dict(normal=window_counts(res["test"]["normal"], s_env, one, rows["test"], data),
                             shuffle=window_counts(res["test"]["normal"], s_env, one, rows["test"], data,
                                                   mix_map=shuffle),
                             mirror=window_counts(res["test"]["mirror"], s_env, one, rows["test"], data))
        segments[name] = segment_counts(res["test"]["normal"], s_env, one, rows["test"], data)
        fit[name] = {k: v for k, v in res.items() if k not in ("test", "val")}

    # --- continuous decisions, fusion with the half-second ear score
    stored = json.loads((ear_dir / "results.json").read_text())["models"][EAR]
    ear_val = ear_logits(data, rows["val"], scale, ear_dir / "ear.pt", args.eval_batch_size)
    ear_test = ear_logits(data, rows["test"], scale, ear_dir / "ear.pt", args.eval_batch_size)
    if args.smoke:                                          # subject subset: score the replayed decisions instead
        lookup = dict(zip(stored["test_rows"], stored["predictions"]))
        stored_pred = np.array([lookup[r] for r in test_rows[known]])
        agree = float(np.mean((ear_test[known] >= 0) == stored_pred))
        stored = arm(ear_test >= 0, test, targets, labels, known, test_rows)
    else:
        np.testing.assert_array_equal(stored["test_rows"], test_rows[known])
        agree = float(np.mean((ear_test[known] >= 0) == np.asarray(stored["predictions"])))
    if agree < 0.995:
        raise ValueError(f"Replayed ear decisions differ from the stored run ({agree:.2%} agreement)")
    fit["ear_replay_agreement"] = agree

    def per_row(r_by_row, s_src, row_ids):
        return {row: s_src[int(data["mix_idx"][row])] for row in row_ids.tolist()}

    r_val = reconstruct(model, data, rows["val"], scale, args.eval_batch_size)
    labels_val = targets.direction[fold["val"]]
    tracks = {}
    for split, r_by_row, ear in (("val", r_val, ear_val), ("test", r_test, ear_test)):
        s_rows = per_row(r_by_row, s_all, rows[split])
        tracks[split] = dict(track_2s=update_scores(r_by_row, s_rows, w, rows[split], lags),
                             track_since_switch=update_scores(r_by_row, s_rows, w, rows[split], lags,
                                                              ear_pred=ear >= 0))
        for name, res in ridge.items():
            r_src = res["val"] if split == "val" else res["test"]["normal"]
            tracks[split][f"{name}_2s"] = update_scores(r_src, per_row(r_src, s_env, rows[split]), one,
                                                        rows[split], lags)
    models = {EAR: stored}
    for name, scores in tracks["test"].items():
        models[name] = arm(scores >= 0, test, targets, labels, known, test_rows)
    fit["fusion"] = {}
    for name in ("track_2s", "track_since_switch"):
        f = fit_fusion(ear_val, tracks["val"][name], labels_val)
        fit["fusion"][name] = f
        models[f"fused_{name}"] = arm(apply_fusion(f, ear_test, tracks["test"][name]), test, targets, labels, known,
                                      test_rows)
    return dict(models=models, windows=windows, segments=segments, fit=fit)


# ================================================================ main
def load_data(args):
    recordings = json.loads((CACHE_DIR / "listens.json").read_text())
    signals, index = load_trials(recordings, torch.device("cpu"))
    recordings.sort(key=lambda row: index[row["subject"], row["trial"]])
    subjects = np.array([row["subject"] for row in recordings])
    mixtures = np.array([row["mix_file"] for row in recordings])
    names, subject_ids = np.unique(subjects, return_inverse=True)
    cache = np.load(AUDIO_CACHE)
    mix_names = sorted(cache.keys())
    audio = torch.from_numpy(np.stack([cache[m] for m in mix_names]))                 # (M, 2, F, 3840)
    labels128 = np.full((len(recordings), signals.shape[1]), -1, dtype=np.int8)
    for i, rec in enumerate(recordings):
        for start, end, side in rec["segments"]:
            labels128[i, start:end] = side
    other = {"male": "female", "female": "male"}
    data = dict(signals=signals.to(args.device) if args.gpu_signals else signals, audio=audio,
                mix_idx=torch.tensor([mix_names.index(m) for m in mixtures]),
                labels=torch.from_numpy(labels128[:, 1::2].copy()).long(),
                subjects=subjects, subject_names=names, subject_ids=torch.from_numpy(subject_ids),
                segments=[rec["segments"] for rec in recordings],
                attended_gender=[(rec["left_gender"], other[rec["left_gender"]]) for rec in recordings])
    return recordings, subjects, mixtures, data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grouped", type=Path, default=ROOT / "results/direction_aad/grouped_5fold_seed42")
    p.add_argument("--ear", type=Path, default=ROOT / "results/direction_aad/node_v2_unseen_mixtures_5fold_seed42")
    p.add_argument("--out", type=Path, default=ROOT / "results/direction_aad/track_head_5fold_seed42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--size", choices=("L", "S", "XL"), default="L")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--loss", choices=("dpcc", "infonce"), default="dpcc")
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--skip-ridge", action="store_true")
    p.add_argument("--folds", type=int, nargs="*", help="1-based fold numbers (default: all)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true", help="fold 1, subjects S1-S3, 2 epochs, separate output folder")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available; pass --device cpu for a smoke test")
    args.gpu_signals = args.device == "cuda"
    if args.smoke:
        args.epochs, args.folds = 2, [1]
        args.out = args.out.with_name(args.out.name + "_smoke")
    torch.set_num_threads(4)
    started = time.monotonic()
    group_folds = json.loads((args.grouped / "manifest.json").read_text())["folds"]
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                if k not in ("folds", "device", "eval_batch_size", "gpu_signals")}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(settings=settings, folds=group_folds, audio_cache=str(AUDIO_CACHE), train_windows=TRAIN_WINDOWS,
                    eval_windows=EVAL_WINDOWS, min_purity=MIN_PURITY, ridge_lambdas=RIDGE_LAMBDAS,
                    since_switch_window=SINCE_SWITCH, paired_baseline=EAR)
    path = args.out / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        p.error(f"{args.out} contains a run with different settings")
    write_json(path, manifest)

    recordings, subjects, mixtures, data = load_data(args)
    targets = endpoint_switch.make_targets(recordings)
    windows_obj = Windows(np.empty((targets.direction.size, 0, 0)), targets.direction.ravel(),
                          np.repeat(subjects, UPDATES), np.repeat(mixtures, UPDATES), targets.far_from_press.ravel())
    results = []
    for i, groups in enumerate(group_folds, 1):
        if args.folds and i not in args.folds:
            continue
        fold = {split: np.flatnonzero(np.isin(mixtures, ids)) for split, ids in groups.items()}
        if args.smoke:
            fold = {split: ids[np.isin(subjects[ids], ["S1", "S2", "S3"])] for split, ids in fold.items()}
        name = f"fold_{i:02d}"
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        report = folder / "results.json"
        if report.is_file():
            output = json.loads(report.read_text())
        else:
            print(f"{name}: {len(fold['train'])} train / {len(fold['val'])} val / {len(fold['test'])} test recordings",
                  flush=True)
            output = run_fold(folder, args.grouped / name, args.ear / name, fold, data, targets, args)
            write_json(report, output)
        results.append(output)
        model_names = list(output["models"])
        continuous, n, n_2s = summarize([r["models"] for r in results], windows_obj, targets, model_names,
                                        paired_baseline=EAR)
        window_stats = {m: {cond: window_summary([r["windows"][m][cond] for r in results])
                            for cond in output["windows"][m]} for m in output["windows"]}
        segment_stats = {m: window_summary([{"segment": r["segments"][m]} for r in results])["segment"]
                         for m in output["segments"]}
        write_json(args.out / "summary.json", dict(
            completed_folds=len(results), n_test=n, n_test_2s=n_2s, windows=window_stats, segments=segment_stats,
            continuous=continuous, elapsed_seconds=time.monotonic() - started,
            peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0))
        line = " | ".join(f"{m} {s['two_second_cadence']['mean_subject_accuracy']:.2%}" for m, s in continuous.items())
        win = " | ".join(f"{m} 4 s {window_stats[m]['normal'][str(4 * FS)]['balanced_accuracy']:.2%}"
                         for m in window_stats)
        print(f"{len(results)} folds | {line}\n  windows: {win}", flush=True)
    print(f"Done in {(time.monotonic() - started) / 60:.1f} min | {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
