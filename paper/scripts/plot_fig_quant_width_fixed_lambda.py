"""Transmitted-size change vs FP32 for each MLP quantization width, truck, 5 lambdas (AnchorCondNorm excluded).
Data: results/quant_width_fixed_lambda_truck.json ('excl'). Writes figures/fig_quant_width_ratio.pdf/.png."""
import json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("/workspace/HAC-plus/paper/results/quant_width_fixed_lambda_truck.json"))["excl"]
V = ["fp16", "fp8", "int8", "int6", "int4", "fp4", "int2"]
lab = ["FP16", "FP8", "INT8", "INT6", "INT4", "FP4", "INT2"]
lams = sorted(d)
cols = ["#0b3d73", "#1f5fa8", "#3a82c9", "#6aa6dc", "#9cc6ea"]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for l, c in zip(lams, cols):
    ax.plot(range(len(V)), [d[l][v] for v in V], marker="o", ms=4, lw=1.6, color=c, label=f"$\\lambda$={l}")
ax.axhline(0, color="#444444", lw=0.8)
ax.set_yscale("symlog", linthresh=20)
T=[-20,-10,0,10,100,300]
ax.set_yticks(T); ax.set_yticklabels([f"{t:+d}" if t else "0" for t in T])
ax.set_xticks(range(len(V))); ax.set_xticklabels(lab)
ax.set_ylabel("Size change vs FP32 (%)")
ax.grid(axis="y", color="#dddddd", lw=0.6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"/workspace/HAC-plus/paper/figures/fig_quant_width_ratio.{ext}", dpi=200)
print("ok")
