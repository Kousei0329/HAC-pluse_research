"""Teaser figure for the introduction (page 1): what CARL-GS changes and what it buys.

Top: the problem (hash-grid collisions, measured on the official HAC++) and the
CARL-GS additions to the entropy model.
Bottom: BD-Rate of CARL-GS against the official HAC++ trained in the same
environment (results/bd_rate_carlgs_vs_all.json) and the feat bits/element
reduction (results/entropy_calibration_summary.json values quoted in the paper).
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
BD = json.load(open(os.path.join(HERE, "../results/bd_rate_carlgs_vs_all.json")))["HAC++"]

RED = (0.839, 0.153, 0.157)      # CARL-GS colour used in fig_rd_all5
GREY = "#666666"
INK = "#191919"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(3.6, 1.42))
gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.0], hspace=0.62)

# ---------------- top: concept (one row) ----------------
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 2.0); ax.axis("off")
ax.set_title("(a) Context lost in HAC++ and what CARL-GS adds", fontsize=6.2, loc="left", color=INK, pad=2)

def box(x, y, w, h, text, fc, ec, bold=False, fs=5.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(x0, y0, x1, y1, c=GREY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=c))

lc = (1.0, 0.93, 0.93)
box(0.0, 0.05, 2.85, 1.85, "HAC++ hash grid:\n81–99% of positions\nshare an entry", "#eeeeee", GREY, fs=5.3)
box(3.3, 0.05, 3.75, 1.85, "+ causal_knn, LevelSEGate,\nAnchorCondNorm\n+ RENO, INT8 MLPs", lc, RED, fs=5.3)
box(7.6, 0.05, 2.35, 1.85, "feat bits\n−11 to −25%", "#ffffff", RED, bold=True, fs=5.3)
arrow(2.87, 0.97, 3.27, 0.97); arrow(7.07, 0.97, 7.57, 0.97, RED)

# ---------------- bottom: results ----------------
bx = fig.add_subplot(gs[1])
order = [("DB", "DB"), ("NeRF", "NeRF-Syn."), ("Bungee", "Bungee"),
         ("Mip360", "Mip360"), ("TT", "T&T†")]
vals = [BD[k]["bd_rate"] for k, _ in order]
xs = range(len(order))
bars = bx.bar(xs, vals, width=0.5, color=[RED] * 4 + ["white"], edgecolor=RED, lw=0.9)
bars[-1].set_hatch("////")
for x, v in zip(xs, vals):
    bx.text(x, v - 2.5, f"{v:.1f}%".replace("-", "−"), ha="center", va="top", fontsize=5.2, color=INK)
bx.axhline(0, color=INK, lw=0.6)
bx.set_xticks(list(xs)); bx.set_xticklabels([n for _, n in order], fontsize=5.6)
bx.set_ylim(-62, 3); bx.set_yticks([0, -20, -40])
bx.set_ylabel("%", fontsize=5.6, labelpad=1)
bx.tick_params(axis="both", labelsize=5.6, pad=1)
bx.spines[["top", "right"]].set_visible(False)
bx.grid(axis="y", color="#e5e5e5", lw=0.5); bx.set_axisbelow(True)
bx.set_title("(b) BD-Rate vs. HAC++ (lower is better)", fontsize=6.2, loc="left", color=INK, pad=2)

OUT = os.path.join(HERE, "../figures")
fig.savefig(f"{OUT}/fig_teaser.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/fig_teaser.png", dpi=250, bbox_inches="tight")
