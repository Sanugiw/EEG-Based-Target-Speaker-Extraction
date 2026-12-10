"""Linear matcher head on the one EEG encoder (side-aware NODE_V2 copy, C.SIDE_RUN; frozen).

    python linmatch.py              # train (early stopping on validation AUC) -> checkpoints/.../linmatch_best.pt
    python linmatch.py --export     # evidence for every listen -> cache/.../evidence_linmatch.npz (sidemap.py format)
                                    #   + results/.../linmatch.md / .json (AUC per split, diagnose.py's analysis)
    python linmatch.py --smoke      # a few steps on a few listens

Why: NODE_V2's nonlinear matcher (speech tower + e(t)) reaches AUC 0.75 per 2 s window on the training stimuli but
0.55 on new ones: it learned the 44 training stimuli. A linear backward model (the standard in attention decoding)
cannot memorise speech: a causal linear filter over 0-0.5 s of the encoder's subject-adapted EEG reconstructs
LM_COMP speech envelopes, which are learned linear mixes of the talkers' 28 Mel bands, and each talker is scored by
the Pearson correlation over the last 2 s (EEG at t against speech at t - 0.5 s, so the score stays causal).
Loss: 2-way cross-entropy attended vs unattended per 2 s window (purity >= 0.8), as NODE_V2's matcher was trained,
on 20 s crops with NODE_V2's side-blind augmentation (hemisphere mirror, electrode dropout, noise, stream swap).
The export keeps the encoder's own hazard and ear logit, so sidemap.py (Option A filter) runs on it unchanged:
    python sidemap.py --evidence ../../cache/switch_tse/v2/evidence_linmatch.npz --tag sidemap_linmatch
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

import config as C
import switch as S
from data import load_mel_norm
from eeg import EEGEvidence, EEGStore, N0, WIN, HOP, cpad, decision_targets, decision_times, window_labels, \
    windowed_pearson
from switching import LAG_N, Crops, full_batch

K = int(C.LM_LAG_S * C.MODEL_FS) + 1                            # 33 taps at 64 Hz
SP_OFF = LAG_N // 2                                             # speech frames (64 Hz) before the scored part
BEST, LAST, HIST = (C.CKPT_DIR / f"{C.LM_TAG}_{n}" for n in ("best.pt", "last.pt", "history.json"))
EV_PATH = C.CACHE_DIR / f"evidence_{C.LM_TAG}.npz"


class LinearMatcher(nn.Module):
    """adapted EEG (B, 62, T128 with warm-up) + Mel of two streams (B, 2, 28, lag + out) -> scores (B, 2, n_dec)."""

    def __init__(self):
        super().__init__()
        self.eeg = nn.Conv1d(C.N_CH, C.LM_COMP, K, bias=False)
        self.band = nn.Conv1d(28, C.LM_COMP, 1, bias=False)
        nn.init.normal_(self.eeg.weight, std=1e-2)
        with torch.no_grad():
            self.band.weight.copy_(1 / 28 + 1e-2 * torch.randn_like(self.band.weight))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def scale(self):
        return self.log_scale.exp().clamp(1.0, 100.0)

    def forward(self, x, sp):
        y = self.eeg(cpad(F.avg_pool1d(x, 2), K - 1))[..., N0:]    # y(t) from EEG t-0.5 s .. t
        T = y.shape[-1]
        B, S_, nf, L = sp.shape
        s = F.avg_pool1d(self.band(sp.reshape(B * S_, nf, L)), 2).view(B, S_, C.LM_COMP, -1)
        s = s[..., SP_OFF - (K - 1):SP_OFF - (K - 1) + T]          # speech at t - 0.5 s
        return windowed_pearson(y[:, None], s, WIN, HOP)


def build(device):
    listens = S.load_listens()
    store = EEGStore(listens)
    evid = EEGEvidence(len(store.subjects), side_aware=True)
    print(f"encoder: {evid.load_node_v2(run=C.SIDE_RUN)}")
    for name, p in evid.named_parameters():
        p.requires_grad_(C.LM_TRAIN_ADAPTER and name.startswith("enc.adapter."))
    return evid.to(device).eval(), LinearMatcher().to(device), store, listens


def adapted(evid, eeg, subj):
    with torch.set_grad_enabled(C.LM_TRAIN_ADAPTER and torch.is_grad_enabled()):
        return evid.enc.adapter(eeg, subj)


@torch.no_grad()
def margins(evid, head, store, mel, listens, device, batch=12, full=False):
    """Whole trials -> per listen dict(margin, target, valid) (+ haz, ear, node_margin with full=True)."""
    head.eval()
    out = []
    for i in range(0, len(listens), batch):
        chunk = listens[i:i + batch]
        eeg, sp, lab, subj = (torch.from_numpy(v).to(device) for v in full_batch(store, mel, chunk))
        sc = head(adapted(evid, eeg, subj), sp)
        target, valid = decision_targets(lab, sc.shape[-1])
        r = dict(margin=sc[:, 0] - sc[:, 1], target=target, valid=valid)
        if full:
            _, nm, haz, ear = evid.evidence_side(eeg, subj, sp)
            r.update(haz=haz, ear=ear, node_margin=nm)
        out += [{k: v[j].float().cpu().numpy() for k, v in r.items()} for j in range(len(chunk))]
    head.train()
    return out


def auc(rows):
    m, t = [], []
    for r in rows:
        ok = (r["valid"] > 0.5) & ((r["target"] < 0.01) | (r["target"] > 0.99))
        m.append(r["margin"][ok]); t.append(r["target"][ok] > 0.5)
    m, t = np.concatenate(m), np.concatenate(t)
    return float(roc_auc_score(t, m)), float(((m > 0) == t).mean())


def train(device, smoke=False):
    torch.manual_seed(C.SEED)
    evid, head, store, listens = build(device)
    mel = load_mel_norm()
    tr = [l for l in listens if l["split"] == "train"]
    va = [l for l in listens if l["split"] == "val"]
    if smoke:
        va = va[:12]
    steps = 5 if smoke else C.LM_STEPS
    loader = DataLoader(Crops(store, tr, mel, steps * C.LM_BATCH), batch_size=C.LM_BATCH, num_workers=0)
    params = list(head.parameters()) + [p for p in evid.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=C.LM_LR, weight_decay=C.LM_WD)
    hist, best, bad, ep0 = [], -1.0, 0, 0
    if LAST.exists() and not smoke:
        ck = torch.load(LAST, map_location="cpu", weights_only=False)
        head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"])
        if ck.get("adapter") is not None:
            evid.enc.adapter.load_state_dict(ck["adapter"])
        hist, best, bad, ep0 = ck["hist"], ck["best"], ck["bad"], ck["epoch"]
        print(f"resumed at epoch {ep0} (best val AUC {best:.4f})")
    if ep0 and bad >= C.LM_PATIENCE:
        print("already finished"); return
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for ep in range(ep0 + 1, (2 if smoke else C.LM_EPOCHS) + 1):
        t0, tot, n = time.time(), 0.0, 0
        for b in loader:
            eeg, sp, lab, subj = (b[k].to(device, non_blocking=True) for k in ("eeg", "sp", "lab", "subj"))
            sc = head(adapted(evid, eeg, subj), sp)
            wl, pur = window_labels(lab, WIN, HOP)
            ok = pur >= 0.8
            att, un = sc.gather(1, wl[:, None])[:, 0], sc.gather(1, (1 - wl)[:, None])[:, 0]
            logits = torch.stack([att, un], -1)[ok] * head.scale()
            if not len(logits):
                continue
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        v_auc, v_acc = auc(margins(evid, head, store, mel, va, device))
        rec = dict(epoch=ep, loss=tot / max(n, 1), val_auc=v_auc, val_acc=v_acc, sec=time.time() - t0)
        hist.append(rec)
        better = v_auc > best
        best, bad = (v_auc, 0) if better else (best, bad + 1)
        print(f"epoch {ep}  loss {rec['loss']:.4f}  val AUC {v_auc:.4f}  acc {v_acc:.4f}  {rec['sec']:.0f} s"
              + ("  *" if better else ""), flush=True)
        if smoke:
            continue
        state = dict(head=head.state_dict(), adapter=evid.enc.adapter.state_dict() if C.LM_TRAIN_ADAPTER else None)
        if better:
            torch.save(dict(state, epoch=ep, val_auc=v_auc), BEST)
        torch.save(dict(state, opt=opt.state_dict(), hist=hist, best=best, bad=bad, epoch=ep), LAST)
        HIST.write_text(json.dumps(hist, indent=1))
        if bad >= C.LM_PATIENCE:
            break
    print(f"done: best val AUC {best:.4f} -> {BEST}")


def export(device):
    evid, head, store, listens = build(device)
    ck = torch.load(BEST, map_location="cpu", weights_only=False)
    head.load_state_dict(ck["head"])
    if ck.get("adapter") is not None:
        evid.enc.adapter.load_state_dict(ck["adapter"])
    print(f"head: {BEST} (epoch {ck['epoch']}, val AUC {ck['val_auc']:.4f})")
    rows = margins(evid, head, store, load_mel_norm(), listens, device, full=True)
    times, out = decision_times(), {}
    for l, r in zip(listens, rows):
        key = f"{l['subject']}_t{l['trial']}"
        for name in ("margin", "haz", "ear", "target", "valid", "node_margin"):
            out[f"{key}__{name}"] = r[name]
        out[f"{key}__times"] = times
    np.savez(EV_PATH, **out)
    print(f"-> {EV_PATH}")
    res = {"epoch": ck["epoch"]}
    for split in ("train", "val", "test"):
        sel = [r for l, r in zip(listens, rows) if l["split"] == split]
        a, acc = auc(sel)
        na, nacc = auc([dict(r, margin=r["node_margin"]) for r in sel])
        res[split] = dict(auc=a, acc=acc, node_auc=na, node_acc=nacc)
    import diagnose
    res["diagnosis"] = diagnose.evidence_report(C.LM_TAG)
    md = ["## Linear matcher head on the side-aware encoder (per 2 s window, pure windows)", "",
          "| Split | Linear head AUC | accuracy | convside matcher AUC | accuracy |", "|---|---|---|---|---|"]
    md += [f"| {s} | {res[s]['auc']:.3f} | {100 * res[s]['acc']:.1f} % | {res[s]['node_auc']:.3f} | "
           f"{100 * res[s]['node_acc']:.1f} % |" for s in ("train", "val", "test")]
    d = res["diagnosis"]
    md += ["", "Causal averaging (test, one attention state): " + "; ".join(
        f"{k}: AUC {v['test']['auc']:.3f}, {100 * v['test']['acc']:.1f} %" for k, v in d["integration"].items()) + ".",
           "", f"Per-subject test AUC: mean {np.mean(list(d['subjects'].values())):.3f}, range "
           f"{min(d['subjects'].values()):.2f}-{max(d['subjects'].values()):.2f}.",
           "", f"Switch-aligned accumulation with the true switch times: {100 * d['parity_true']['test']['acc']:.1f} %; "
           f"whole trial, start side right in {100 * d['parity_true']['whole_trial_test']:.1f} % of listens."]
    (C.OUT_DIR / f"{C.LM_TAG}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (C.OUT_DIR / f"{C.LM_TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    export(a.device) if a.export else train(a.device, a.smoke)
