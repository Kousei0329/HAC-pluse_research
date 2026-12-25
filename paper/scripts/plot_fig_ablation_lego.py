"""Regenerates figures/fig_ablation_lego.pdf: RD curves of the lego (NeRF Synthetic)
component ablation (ON vs each component OFF, 5 lambdas, INT8, transmission size).

Data: paper/results/ablation_extra_2026-12/lego_ablation_raw_metrics.json
BD-Rate values in the legend: paper/results/ablation_extra_2026-12/lego_bd_rate_vs_ON.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ablation_extra_2026-12"
raw = json.loads((RES / "lego_ablation_raw_metrics.json").read_text())
bd = json.loads((RES / "lego_bd_rate_vs_ON.json").read_text())

SERIES = [
    ("ON", "ON (full model)", "#f47230", "o", "-"),
    ("causal_knn_OFF", "causal_knn OFF", "#257de0", "s", "--"),
    ("levelgate_OFF", "LevelSEGate OFF", "#d6336c", "v", "--"),
]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.45, 2.6))
for key, name, color, marker, ls in SERIES:
    pts = sorted(raw[key], key=lambda p: p["transmission_MB"])
    x = [p["transmission_MB"] for p in pts]
    y = [p["psnr"] for p in pts]
    label = name if key == "ON" else f"{name} ({bd[key]['bd_rate_pct']:+.1f}%)"
    ax.plot(x, y, ls, color=color, marker=marker, markersize=4.5, linewidth=1.4,
            markeredgecolor="white", markeredgewidth=0.6, label=label,
            zorder=5 if key == "ON" else 3)

ax.set_xscale("log")
ax.set_xlabel("Transmission size (MB, log scale)")
ax.set_ylabel("PSNR (dB)")
ax.grid(True, color="#e3e3e3", linewidth=0.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.6, loc="lower right", frameon=False, title="(BD-Rate vs ON)",
          title_fontsize=5.6, alignment="left", handlelength=2.6, borderaxespad=0.2)
ax.set_title("lego (NeRF Synthetic) ablation", fontsize=8)
fig.tight_layout(pad=0.3)
out = ROOT / "figures" / "fig_ablation_lego.pdf"
fig.savefig(out)
fig.savefig(RES / "fig_ablation_lego.png", dpi=200)
print(out)
