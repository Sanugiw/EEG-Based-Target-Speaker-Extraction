"""Stage 1: train the switching module on NODE_V2, the one EEG encoder, with the switching loss.

    python switching.py              # train; resumable (checkpoints/switch_tse/v2/switch_last.pt)
    python switching.py --smoke      # a few steps + validation on a few listens (~1 min)
    python switching.py --export     # evidence of the trained module for every listen -> evidence_<SWITCH_RUN>.npz

Trained (C.SW_TRAIN): the speech tower, matcher, e(t) head and hazard head of eeg.py (this folder's adapted copy of
NODE_V2, initialised from the trained NODE_V2 run; src/NODE_V2 itself is neither imported nor changed). The EEG
front-end, fast GRU and slow GRU stay frozen. Plus the stay/switch filter (switch.StaySwitchFilter):
dwell-age hazard, EEG-hazard weight, evidence weight.

Loss on 20 s crops of the training listens (2 s EEG warm-up before each):
    switching  BCE of the filter posterior P(left talker attended), run through the forward recursion over the
               crop's 0.25 s decision steps (margin of the last 2 s of matching + EEG hazard), against the fraction
               of each step attended to the left talker
    matching   2-way cross-entropy attended vs unattended talker per 2 s window (purity >= 0.8), as NODE_V2's
               matcher was trained, weight SW_MATCH_W
Speech input: the 28-band log-Mel of the LOUDNESS-NORMALISED talkers (data.py). Augmentation as NODE_V2's side-blind
training: EEG hemisphere mirror, electrode dropout, noise, and swapping the two talker streams (labels flipped).

Stage 1 ends when the validation switching NLL (whole validation listens) reaches SW_TARGET_NLL or has not improved
for SW_PATIENCE epochs. The filter trained here sees in-sample margins, so train.py then refits its scalars on the
validation listens with switch.py before the closed loop uses it.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config as C
import switch as S
from data import load_mel_norm
from eeg import EEGEvidence, EEGStore, decision_targets, decision_times, window_labels

LAG_N = 64                                                      # 0.5 s of speech before the scored part, at 128 Hz
WARM_N = int(C.WARMUP_S * C.EEG_FS)


class Crops(Dataset):
    """Random training crops: eeg (62, warm + out), sp (2, 28, lag + out) normalised Mel of both talkers, lab."""

    def __init__(self, store, listens, mel, length, seed=C.SEED):
        self.store, self.mel, self.length = store, mel, length
        self.out_n = int(C.SW_OUT_S * C.EEG_FS)
        self.items = [l for l in listens if max(int(np.flatnonzero(l["labels"] >= 0)[0]), WARM_N)
                      <= C.TRIAL_SAMPLES - self.out_n]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng, l = self.rng, self.items[self.rng.integers(len(self.items))]
        first = int(np.flatnonzero(l["labels"] >= 0)[0])
        lo, hi = max(first, WARM_N), C.TRIAL_SAMPLES - self.out_n
        o = 2 * int(rng.integers((lo + 1) // 2, hi // 2 + 1))
        eeg = self.store.eeg[l["subject"]][l["trial"], :, o - WARM_N:o + self.out_n].astype(np.float32)
        sp = self.mel[l["mix_file"]][:, :, o - LAG_N:o + self.out_n]
        lab = l["labels"][o:o + self.out_n:2].astype(np.int64)
        if rng.random() < C.MIRROR_P:
            eeg = eeg[C.MIRROR_PERM]
        eeg[rng.random(eeg.shape[0]) < C.ELEC_DROP] = 0.0
        eeg = eeg + C.NOISE_STD * rng.standard_normal(eeg.shape).astype(np.float32)
        if rng.random() < 0.5:                                  # stream swap: side-blind
            sp, lab = sp[::-1], np.where(lab >= 0, 1 - lab, lab)
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
        return dict(eeg=t(eeg), sp=t(sp), lab=t(lab), subj=torch.tensor(self.store.subj_idx[l["subject"]]))


class SwitchNet(torch.nn.Module):
    """eeg.EEGEvidence (NODE_V2's encoder + speech tower + matcher, adapted copy) + the stay/switch filter."""

    def __init__(self, evid, train_listens):
        super().__init__()
        self.sys = evid
        h0, _ = S.gamma_hazard_logits(train_listens)
        self.filt = S.StaySwitchFilter(h0, 0.0, 1.0, [C.SW_BETA0], use_hazard=True)
        for name, p in self.sys.named_parameters():
            p.requires_grad_(any(name.startswith(k) for k in C.SW_TRAIN))

    def forward(self, eeg, subj, sp):
        sc, margin, haz = self.sys.evidence(eeg, subj, sp)
        return sc, margin, haz, self.filt(margin[..., None], haz)


def losses(net, b, device):
    eeg, sp, lab, subj = (b[k].to(device, non_blocking=True) for k in ("eeg", "sp", "lab", "subj"))
    sc, margin, haz, p_left = net(eeg, subj, sp)
    target, valid = decision_targets(lab, margin.shape[1])
    sw = S.bce(p_left, target, valid.float())
    win, hop = int(C.DEC_WIN_S * C.MODEL_FS), int(C.DEC_HOP_S * C.MODEL_FS)
    wl, pur = window_labels(lab, win, hop)
    ok = pur >= 0.8
    att, un = sc.gather(1, wl[:, None])[:, 0], sc.gather(1, (1 - wl)[:, None])[:, 0]
    logits = torch.stack([att, un], -1)[ok] * net.sys.matcher.scale()
    match = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device)) if ok.any() \
        else sw * 0
    return sw, match


def full_batch(store, mel, listens):
    """Whole trials: eeg (B, 62, 7680), sp (B, 2, 28, 7680 - 192), lab (B, 3712) at 64 Hz, subj."""
    eeg = np.stack([store.eeg[l["subject"]][l["trial"]].astype(np.float32) for l in listens])
    sp = np.stack([mel[l["mix_file"]][:, :, WARM_N - LAG_N:] for l in listens])
    lab = np.stack([l["labels"][WARM_N::2] for l in listens]).astype(np.int64)
    subj = np.array([store.subj_idx[l["subject"]] for l in listens])
    return eeg, sp, lab, subj


@torch.no_grad()
def run_listens(net, store, mel, listens, device, batch=12):
    """-> per listen dict(margin, haz, p_left, target, valid) on the decision grid (whole trials)."""
    net.eval()
    out = []
    for i in range(0, len(listens), batch):
        chunk = listens[i:i + batch]
        eeg, sp, lab, subj = (torch.from_numpy(v).to(device) for v in full_batch(store, mel, chunk))
        sc, margin, haz, p_left = net(eeg, subj, sp)
        target, valid = decision_targets(lab, margin.shape[1])
        for j in range(len(chunk)):
            out.append({k: v[j].float().cpu().numpy() for k, v in
                        dict(margin=margin, haz=haz, p_left=p_left, target=target, valid=valid).items()})
    net.train()
    return out


def val_metrics(rows):
    p = np.clip(np.concatenate([r["p_left"][r["valid"] > 0] for r in rows]), 1e-5, 1 - 1e-5)
    y = np.concatenate([r["target"][r["valid"] > 0] for r in rows])
    m = np.concatenate([r["margin"][r["valid"] > 0] for r in rows])
    yl = y > 0.5
    d = (m[yl].mean() - m[~yl].mean()) / np.sqrt(0.5 * (m[yl].var() + m[~yl].var()))
    acc = [np.mean((m > 0)[yl]), np.mean((m < 0)[~yl])]
    return dict(nll=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), d_prime=float(d),
                margin_acc=float(np.mean(acc)), margin_acc_right=float(acc[1]),
                filter_acc=float(np.mean([np.mean((p > 0.5)[yl]), np.mean((p < 0.5)[~yl])])))


def build(device):
    """-> SwitchNet with the trained NODE_V2 weights loaded into eeg.py's copy, the EEG store, all listens."""
    listens = S.load_listens()
    store = EEGStore(listens)
    evid = EEGEvidence(len(store.subjects))
    evid.load_node_v2()
    net = SwitchNet(evid, [l for l in listens if l["split"] == "train"]).to(device)
    return net, store, listens


def train(smoke=False):
    torch.manual_seed(C.SEED)
    device = "cuda"
    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    net, store, listens = build(device)
    mel = load_mel_norm()
    train_l = [l for l in listens if l["split"] == "train"]
    val_l = [l for l in listens if l["split"] == "val"][:12 if smoke else None]
    steps = 3 if smoke else C.SW_STEPS
    dl = DataLoader(Crops(store, train_l, mel, steps * C.SW_BATCH), C.SW_BATCH, num_workers=4, drop_last=True)
    new = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("sys.enc.")]
    enc = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("sys.enc.")]
    opt = torch.optim.AdamW([dict(params=new, lr=C.SW_LR), dict(params=enc, lr=C.SW_ENC_LR)], weight_decay=1e-4)
    pre = "smoke_" if smoke else ""
    last, best_path = C.CKPT_DIR / f"{pre}switch_last.pt", C.CKPT_DIR / f"{pre}switch_best.pt"
    epoch, best, bad, history, done = 0, float("inf"), 0, [], False
    if last.exists() and not smoke:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, best, bad, history, done = ck["epoch"], ck["best"], ck["bad"], ck["history"], ck.get("done", False)
        print(f"resumed switching stage: epoch {epoch}, best val NLL {best:.4f}, done {done}")
    if not done:                                                # NODE_V2 as loaded, before any training
        rec0 = val_metrics(run_listens(net, store, mel, val_l, device))
        print("  start  " + "  ".join(f"{k} {v:.4f}" for k, v in rec0.items()), flush=True)
    while not done:
        t0, sws, mts = time.time(), [], []
        for b in dl:
            sw, match = losses(net, b, device)
            loss = sw + C.SW_MATCH_W * match + net.filt.regulariser()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()
            sws.append(sw.item()); mts.append(match.item())
        epoch += 1
        rec = dict(epoch=epoch, train_switch=float(np.mean(sws)), train_match=float(np.mean(mts)), sec=time.time() - t0)
        rec.update(val_metrics(run_listens(net, store, mel, val_l, device)))
        rec["beta"], rec["w_h"] = float(net.filt.log_beta.exp()[0]), float(net.filt.w_h)
        if rec["nll"] < best:
            best, bad = rec["nll"], 0
            torch.save(dict(model=net.state_dict(), epoch=epoch, best=best), best_path)
        else:
            bad += 1
        history.append(rec)
        reason = "target reached" if best <= C.SW_TARGET_NLL else ("no improvement" if bad >= C.SW_PATIENCE else
                                                                    ("epoch limit" if epoch >= C.SW_EPOCHS else None))
        done = reason is not None or smoke
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, bad=bad,
                        history=history, done=done, reason=reason), last)
        with open(C.CKPT_DIR / f"{pre}switch_history.json", "w") as f:
            json.dump(history, f, indent=1)
        if done:
            print(f"switching stage done ({reason or 'smoke'}): best val NLL {best:.4f} -> {best_path.name}")


def load_trained(device, path=None):
    net, store, listens = build(device)
    ck = torch.load(path or C.CKPT_DIR / "switch_best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    return net.eval(), store, listens


def export(device="cuda"):
    """Evidence of the trained module for every listen (whole trials, clean normalised streams), in the format of
    evidence.py, so switch.py refits the filter on validation and tests it with a perfect extractor."""
    net, store, listens = load_trained(device)
    rows = run_listens(net, store, load_mel_norm(), listens, device)
    times = decision_times()
    out = {}
    for l, r in zip(listens, rows):
        key = f"{l['subject']}_t{l['trial']}"
        out.update({f"{key}__margin": r["margin"], f"{key}__haz": r["haz"], f"{key}__g": r["p_left"],
                    f"{key}__target": r["target"], f"{key}__valid": r["valid"], f"{key}__times": times})
    np.savez(C.CACHE_DIR / f"evidence_{C.SWITCH_RUN}.npz", **out)
    for split in ("val", "test"):
        sel = [r for l, r in zip(listens, rows) if l["split"] == split]
        print(f"  {split}: " + "  ".join(f"{k} {v:.4f}" for k, v in val_metrics(sel).items()))
    print(f"-> {C.CACHE_DIR / f'evidence_{C.SWITCH_RUN}.npz'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    export() if a.export else train(a.smoke)
