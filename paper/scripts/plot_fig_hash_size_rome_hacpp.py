"""RD curves for the HAC++ official hash-table-size ablation on rome (依頼12).

Two panels: total transmission size vs PSNR, and feat-attribute size vs PSNR,
each with log2=13 (baseline) / 15 / 17 curves (3 lambda points each).

Data: paper/results/hash_size_rome_2026-12/hacpp/hash_size_rome_hacpp_raw_metrics.json
BD-Rate values in the legend: paper/results/hash_size_rome_2026-12/hacpp/hash_size_rome_hacpp_bd_rate_vs_log2_13.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "hash_size_rome_2026-12" / "hacpp"
raw = json.loads((RES / "hash_size_rome_hacpp_raw_metrics.json").read_text())
bd = json.loads((RES / "hash_size_rome_hacpp_bd_rate_vs_log2_13.json").read_text())

SERIES = [
    ("13", "log2=13 (baseline)", "#f47230", "o"),
    ("15", "log2=15", "#257de0", "s"),
    ("17", "log2=17", "#d6336c", "^"),
]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))

for ax, size_key, title in [(axes[0], "total_MB", "Total transmission size"),
                             (axes[1], "feat_MB", "feat size")]:
    for key, name, color, marker in SERIES:
        pts = sorted(raw[key], key=lambda p: p[size_key])
        x = [p[size_key] for p in pts]
        y = [p["psnr"] for p in pts]
        if key == "13":
            label = name
        else:
            bd_key = f"bd_rate_{'total' if size_key == 'total_MB' else 'feat'}_pct"
            bd_val = bd[f"log2_{key}_vs_log2_13"][bd_key]
            label = f"{name} ({bd_val:+.1f}%)"
        ax.plot(x, y, "-", color=color, marker=marker, markersize=4.5, linewidth=1.4,
                markeredgecolor="white", markeredgewidth=0.6, label=label,
                zorder=5 if key == "13" else 3)
    ax.set_xlabel(f"{title} (MB)")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(True, color="#e3e3e3", linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5.6, loc="lower right", frameon=False, title="(BD-Rate vs log2=13)",
              title_fontsize=5.6, alignment="left", handlelength=2.2, borderaxespad=0.2)

fig.tight_layout(pad=0.3)
out = ROOT / "figures" / "fig_hash_size_rome_hacpp.pdf"
fig.savefig(out)
fig.savefig(RES / "fig_hash_size_rome_hacpp.png", dpi=200)
print(out)
