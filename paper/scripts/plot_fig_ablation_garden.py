"""Regenerates figures/fig_ablation_garden.pdf: RD curves of the garden
(Mip-NeRF 360) component ablation (all 5 component-OFF configs, 5 lambdas,
INT8, transmission size). ON is plotted as a single marker (only lambda=0.003
was trained for ON on garden before this ablation batch started -- see
command_comparison_precheck.md) since a 5-point ON curve is not available and
BD-Rate vs ON is therefore not computable for garden (see
garden_bd_rate_vs_ON.json); the legend shows a size delta at the one
overlapping lambda (0.003) instead of a BD-Rate percentage.

Data: paper/results/ablation_extra_2026-12/garden_ablation_raw_metrics.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ablation_extra_2026-12"
raw = json.loads((RES / "garden_ablation_raw_metrics.json").read_text())

ON_LAMBDA = 0.003
on_pt = next(p for p in raw["ON"] if p["lambda"] == ON_LAMBDA)

SERIES = [
    ("causal_knn_OFF", "causal_knn OFF", "#257de0", "s", "--"),
    ("anchor_cond_norm_OFF", "AnchorCondNorm OFF", "#00b894", "^", "--"),
    ("context_OFF", "causal_knn + AnchorCondNorm OFF", "#8a5cd1", "D", "--"),
    ("levelgate_OFF", "LevelSEGate OFF", "#d6336c", "v", "--"),
    ("reno_OFF", "RENO OFF (G-PCC)", "#0e9aa7", "P", ":"),
]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.45, 2.6))

for key, name, color, marker, ls in SERIES:
    pts = sorted(raw[key], key=lambda p: p["transmission_MB"])
    at_on_lambda = next(p for p in pts if p["lambda"] == ON_LAMBDA)
    delta_pct = (at_on_lambda["transmission_MB"] / on_pt["transmission_MB"] - 1) * 100
    x = [p["transmission_MB"] for p in pts]
    y = [p["psnr"] for p in pts]
    label = f"{name} ({delta_pct:+.1f}% @ $\\lambda$=0.003)"
    ax.plot(x, y, ls, color=color, marker=marker, markersize=4.5, linewidth=1.4,
            markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)

ax.plot([on_pt["transmission_MB"]], [on_pt["psnr"]], "o", color="#f47230",
        markersize=7, markeredgecolor="white", markeredgewidth=0.8,
        label=f"ON (full model, $\\lambda$=0.003 only)", zorder=5)

ax.set_xscale("log")
ax.set_xlabel("Transmission size (MB, log scale)")
ax.set_ylabel("PSNR (dB)")
ax.grid(True, color="#e3e3e3", linewidth=0.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.2, loc="lower left", frameon=False,
          title="(size delta vs ON @ $\\lambda$=0.003)", title_fontsize=5.2,
          alignment="left", handlelength=2.6, borderaxespad=0.2)
ax.set_title("garden (Mip-NeRF 360) ablation", fontsize=8)
fig.tight_layout(pad=0.3)
out = ROOT / "figures" / "fig_ablation_garden.pdf"
fig.savefig(out)
fig.savefig(RES / "fig_ablation_garden.png", dpi=200)
print(out)
