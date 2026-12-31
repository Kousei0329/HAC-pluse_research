"""CONFIRMATION-ONLY figure for the ablation_bilbao_2026-12 batch (not a paper
figure): RD curves of the bilbao (BungeeNeRF) component ablation (ON vs each
component OFF, 5 lambdas, INT8). Modeled on plot_fig_ablation_rome.py's style
but written only under paper/results/ablation_bilbao_2026-12/ -- does NOT
touch paper/figures/ or any .tex file.

Data: paper/results/ablation_bilbao_2026-12/bilbao_ablation_raw_metrics.json
BD-Rate values in the legend: paper/results/ablation_bilbao_2026-12/bilbao_bd_rate_vs_ON.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ablation_bilbao_2026-12"
raw = json.loads((RES / "bilbao_ablation_raw_metrics.json").read_text())
bd = json.loads((RES / "bilbao_bd_rate_vs_ON.json").read_text())

SERIES = [
    ("ON", "ON (full model)", "#f47230", "o", "-"),
    ("causal_knn_OFF", "causal_knn OFF", "#257de0", "s", "--"),
    ("anchor_cond_norm_OFF", "AnchorCondNorm OFF", "#00b894", "^", "--"),
    ("context_OFF", "causal_knn + AnchorCondNorm OFF", "#8a5cd1", "D", "--"),
    ("levelgate_OFF", "LevelSEGate OFF", "#d6336c", "v", "--"),
    ("reno_OFF", "RENO OFF (G-PCC)", "#0e9aa7", "P", ":"),
]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for key, name, color, marker, ls in SERIES:
    pts = sorted(raw[key], key=lambda p: p["transmission_MB"])
    x = [p["transmission_MB"] for p in pts]
    y = [p["psnr"] for p in pts]
    label = name if key == "ON" else f"{name} ({bd[key]['bd_rate_pct']:+.1f}%)"
    ax.plot(x, y, ls, color=color, marker=marker, markersize=4.5, linewidth=1.4,
            markeredgecolor="white", markeredgewidth=0.6, label=label,
            zorder=5 if key == "ON" else 3)

ax.set_xscale("log")
ax.set_xticks([7, 8, 10, 12, 15, 20])
ax.set_xticklabels(["7", "8", "10", "12", "15", "20"])
ax.set_xlim(6.5, 21)
ax.minorticks_off()
ax.set_ylim(27.3, 28.5)
ax.set_xlabel("Transmission size (MB, log scale)")
ax.set_ylabel("PSNR (dB)")
ax.set_title("BungeeNeRF bilbao -- component ablation (confirmation plot)", fontsize=7)
ax.grid(True, color="#e3e3e3", linewidth=0.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.6, loc="upper left", frameon=False, title="(BD-Rate vs ON)",
          title_fontsize=5.6, alignment="left", handlelength=2.6, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
out = RES / "fig_ablation_bilbao.png"
fig.savefig(out, dpi=200)
print(out)
