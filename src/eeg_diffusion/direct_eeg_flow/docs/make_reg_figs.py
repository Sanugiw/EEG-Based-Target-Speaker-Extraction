"""Figures for the regularisation report: main vs reg training curves and test bars."""
import json, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = "checkpoints/eeg_diffusion/direct_eeg_flow"; R = "results/eeg_diffusion/direct_eeg_flow"
O = "src/eeg_diffusion/direct_eeg_flow/docs/figs"
col = {"main": "#7f7f7f", "reg": "#2e7d32"}; lab = {"main": "main (no regularisation)", "reg": "reg (regularised)"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for r in ["main", "reg"]:
    h = pd.read_csv(f"{C}/{r}/training_history.csv"); v = h.dropna(subset=["val_sisdr"])
    ax[0].plot(h.epoch, -h.l_sisdr, color=col[r], label=lab[r])
    ax[1].plot(v.epoch, v.val_sisdr, "o-", ms=3, color=col[r], label=lab[r])
    ax[2].plot(v.epoch, 100 * v.val_select, "o-", ms=3, color=col[r], label=lab[r])
    b = v.loc[v.val_sisdr.idxmax()]; ax[1].plot(b.epoch, b.val_sisdr, "*", ms=14, color=col[r])
ax[0].set(title="training SI-SDR (dB, from the loss term)", xlabel="epoch")
ax[1].set(title="validation SI-SDR, 96 windows (dB)\n(star = saved best checkpoint)", xlabel="epoch")
ax[2].set(title="validation correct talker (%)", xlabel="epoch")
for a in ax: a.grid(alpha=.3)
ax[1].legend(); fig.tight_layout(); fig.savefig(f"{O}/reg_curves.png", dpi=160)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); w = .38
conds = ["real", "none", "shuffled"]; names = ["matched EEG", "no EEG", "shuffled EEG"]
for i, r in enumerate(["main", "reg"]):
    d = json.load(open(f"{R}/{r}/test_best_sisdr_ema/summary.json"))["panel_96"]
    x = [k + (i - .5) * w for k in range(3)]
    ax[0].bar(x, [d[c]["sisdr"]["mean"] for c in conds], w, color=col[r], label=lab[r])
    ax[1].bar(x, [100 * d[c]["correct"] for c in conds], w, color=col[r], label=lab[r])
for a, t in zip(ax, ["test SI-SDR, 96 windows (dB)", "test correct talker (%)"]):
    a.set_xticks(range(3), names); a.set_title(t); a.grid(axis="y", alpha=.3)
ax[1].axhline(50, ls="--", color="k", lw=.8); ax[1].set_ylim(40, 75); ax[0].legend()
fig.tight_layout(); fig.savefig(f"{O}/reg_test_bars.png", dpi=160)
