"""Figures for report_v0 (static PDF). Numbers are copied from the p032 member configs and ledger.csv / CLAUDE.md.
.venv/bin/python report_v0/make_figs.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
S1, S2 = "#2a78d6", "#eb6834"  # reference categorical slots 1 and 2
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# 1) identity sampling shares, phase 1 (steps 0-3399) vs phase 2 (steps 3400-3999); config shares / their sum
groups = ["FLAG train", "MAV v1", "VoxCeleb2 dev\n(other)", "VoxCeleb2\ntest", "VoxBlink2\n(other)",
          "VoxCeleb2 dev\nSouth Asian", "VoxBlink2\nSouth Asian"]
p1 = [0.2, 0.05, 0.4, 0.05, 0.05, 0.1, 0.1]
p2 = [0.3, 0.05, 0.05, 0.025, 0.025, 0.25, 0.25]
p1 = [100 * x / sum(p1) for x in p1]
p2 = [100 * x / sum(p2) for x in p2]
fig, ax = plt.subplots(figsize=(6.6, 2.6))
x = range(len(groups))
w = 0.38
b1 = ax.bar([i - w / 2 - 0.01 for i in x], p1, w, color=S1, label="phase 1: steps 0-3399 (85%)")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], p2, w, color=S2, label="phase 2: steps 3400-3999 (15%)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.0f}", ha="center",
                va="bottom", fontsize=7, color=INK2)
ax.set_xticks(list(x), groups, fontsize=7.5)
ax.set_ylabel("share of batch identities (%)")
ax.set_ylim(0, 48)
grid(ax)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "shares.pdf")
plt.close(fig)

# 2) learning-rate schedule: linear warm-up 200 steps, cosine decay to 0 at 4000; phase switch at 3400
steps, warm, lr = 4000, 200, 1e-3
s = list(range(steps))
y = [lr * ((t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / (steps - warm)))) for t in s]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.plot(s, [v * 1e3 for v in y], color=S1, lw=2)
ax.axvline(3400, color=INK2, lw=0.8, ls="--")
ax.text(3350, 0.93, "phase 2\nsampling", ha="right", va="top", fontsize=7, color=INK2)
ax.set_xlabel("step")
ax.set_ylabel("learning rate (x1e-3)")
ax.set_xlim(0, steps)
ax.set_ylim(0, 1.05)
grid(ax)
fig.tight_layout()
fig.savefig(OUT / "lr.pdf")
plt.close(fig)

# 3) real CodaBench overall EER of the compliant systems (dev phase), ledger.csv / CLAUDE.md
hist = [("p013", 23.16, "2 linear\nheads"), ("p016", 19.90, "4-head\nfamily"), ("p017", 18.63, "all ids,\nVoxBlink2"),
        ("p019", 17.90, "two-phase\nsampling"), ("p020", 17.83, "6,190 SA\nVB2 spk."), ("p021", 17.69, "VB2 voice\nencoder"),
        ("p024", 17.25, "SigLIP,\nage cue"), ("p025", 16.95, "+PE-Core\nL"), ("p026", 16.82, "+PE-Core\nG"),
        ("p027", 16.71, "+MetaCLIP2-H,\n6 seeds"), ("p029", 16.36, "MetaCLIP2\nH -> G"),
        ("p030", 16.22, "drop e_s2\nmembers"), ("p031", 15.97, "face flip\naveraging"),
        ("p032", 15.74, "age-cue\nconfidence")]
fig, ax = plt.subplots(figsize=(7.4, 2.9))
xs = list(range(len(hist)))
ax.plot(xs, [h[1] for h in hist], color=S1, lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
for i, (n, v, t) in enumerate(hist):
    ax.text(i + 0.1, v + 0.2, f"{v:.2f}", ha="left", fontsize=7, color=INK)
ax.set_xticks(xs, [f"{n}\n{t}" for n, _, t in hist], fontsize=6.2)
ax.set_ylabel("CodaBench overall EER (%)")
ax.set_ylim(15, 24.5)
grid(ax)
fig.tight_layout()
fig.savefig(OUT / "history.pdf")
plt.close(fig)
print("figures in", OUT)
