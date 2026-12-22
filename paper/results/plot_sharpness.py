"""Figure: sharpness of the feat prediction, HAC++ vs CARL-GS (lambda=0.003, FP32 MLPs).

For each dataset (scenes where both methods were measured), the distribution of
  predicted sd / Q   (solid)   and   actual |x - mu| / Q   (dashed)
on a log2 axis, averaged over scenes. Data: sharpness/*.json (measure_sharpness.py),
plus sharpness/remote/*.json for CARL-GS checkpoints measured on the other machine.
"""
import glob, json, os, statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"official": "#257de0", "carl": "#f47230"}
LAB = {"official": "HAC++ (official)", "carl": "CARL-GS"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
DS = [("tt", "Tanks and Temples"), ("db", "Deep Blending"), ("nf", "NeRF Synthetic"),
      ("bg", "BungeeNeRF"), ("mip", "Mip-NeRF360")]

def load(repo, ds):
    out = {}
    for f in glob.glob(f"{HERE}/sharpness/{repo}_{ds}_*.json") + glob.glob(f"{HERE}/sharpness/remote/{repo}_{ds}_*.json"):
        out[os.path.basename(f)[len(repo) + len(ds) + 2:-5]] = json.load(open(f))
    return out

EXCLUDE = {"tt": {"train"}}
panels, summary = [], {}
for ds, name in DS:
    o, c = load("official", ds), load("carl", ds)
    # train (Tanks and Temples) is excluded from the local-information analyses: its CARL-GS
    # checkpoints use an anchor_rate_weight chosen per lambda, unlike every other scene.
    scenes = sorted((set(o) & set(c)) - EXCLUDE.get(ds, set()))
    if scenes:
        panels.append((ds, name, scenes, o, c))

fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.3), sharey=True)
axes = np.atleast_1d(axes)
for ax, (ds, name, scenes, o, c) in zip(axes, panels):
    edges = np.array(o[scenes[0]]["log2_edges"]); xs = 0.5 * (edges[1:] + edges[:-1])
    summary[ds] = {"scenes": scenes}
    for repo, D in (("official", o), ("carl", c)):
        for key, ls in (("hist_log2_sd", "-"), ("hist_log2_err", "--")):
            y = np.mean([D[s][key] for s in scenes], axis=0) / (edges[1] - edges[0])
            ax.plot(xs, y, color=COL[repo], lw=1.6 if ls == "-" else 1.2, ls=ls)
        summary[ds][repo] = {k: st.mean(D[s][k] for s in scenes)
                             for k in ("median_sd", "median_err", "median_err_over_sd", "bits_per_element")}
    so, sc = summary[ds]["official"], summary[ds]["carl"]
    ax.text(0.02, 0.97, f"median sd/Q  {so['median_sd']:.2f}→{sc['median_sd']:.2f}\n"
                        f"median |err|/Q {so['median_err']:.2f}→{sc['median_err']:.2f}",
            transform=ax.transAxes, fontsize=6.3, color=INK, va="top")
    ax.set_title(f"{name} (n={len(scenes)})", fontsize=8, color=INK)
    ax.set_xlim(-6, 4); ax.set_ylim(0, 0.45); ax.set_xticks([-6, -4, -2, 0, 2, 4])
    ax.set_xticklabels([f"$2^{{{t}}}$" for t in (-6, -4, -2, 0, 2, 4)])
    ax.set_xlabel("value / Q (log scale)", fontsize=7, color=INK2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=6.5); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("density (per log2 unit)", fontsize=7, color=INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL["official"], lw=1.6, label=LAB["official"]),
     Line2D([], [], color=COL["carl"], lw=1.6, label=LAB["carl"]),
     Line2D([], [], color=INK2, lw=1.6, ls="-", label="predicted sd / Q"),
     Line2D([], [], color=INK2, lw=1.2, ls="--", label="actual |x − μ| / Q")]
fig.legend(handles=h, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
fig.savefig(f"{HERE}/../figures/fig_sharpness.pdf", bbox_inches="tight")
fig.savefig(f"{HERE}/sharpness/fig_sharpness.png", dpi=200, bbox_inches="tight")
json.dump(summary, open(f"{HERE}/sharpness/summary.json", "w"), indent=1)
for ds, v in summary.items():
    print(ds, len(v["scenes"]), {r: {k: round(x, 3) for k, x in v[r].items()} for r in ("official", "carl")})
