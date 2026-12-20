"""Fig: entropy side-information MLP size (truck, lambda=0.001).
HAC++ official: MLPs 0.3305 MB of Total 9.5774 MB (outputs.log of
HAC-plus-origin/outputs/experiments/multi_lambda_comparison_2026-06-13_12-25-30/tandt/truck/lambda_0.001).
CARL-GS: mlp_grid+mlp_deform+causal_knn, total size with AnchorCondNorm and RENO weights excluded."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

configs = ["HAC++\n(official)", "CARL-GS\n(FP32)", "CARL-GS\n(INT8)"]
mlp_mb = [0.33, 1.47, 0.45]
pct = [3.4, 13.7, 4.6]
colors = ["#7f7f7f", "#d62728", "#2ca02c"]

fig, ax1 = plt.subplots(figsize=(4.2, 3.2))
bars = ax1.bar(configs, mlp_mb, color=colors, width=0.55)
ax1.set_ylabel("Entropy side-info MLP size (MB)")
for b, m, p in zip(bars, mlp_mb, pct):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.04, f"{m:.2f} MB\n({p}% of total)",
             ha="center", va="bottom", fontsize=8.5)
ax1.set_ylim(0, 1.85)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_title("MLP side-information size (truck, $\\lambda$=0.001)", fontsize=10)
fig.tight_layout()
OUT = "/workspace/HAC-plus/paper/figures"
fig.savefig(f"{OUT}/fig_mlp_size_growth.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/fig_mlp_size_growth.png", dpi=200, bbox_inches="tight")
