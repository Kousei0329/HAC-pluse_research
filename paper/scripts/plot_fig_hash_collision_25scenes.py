"""Per-level 3D hash-grid collision rate, official HAC++ (lambda=0.003), dataset means over 25 scenes.
Data: results/hash_collision_official_hacpp_l0.003.json. Writes figures/fig_hash_collision.pdf/.png."""
import json, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("/workspace/HAC-plus/paper/results/hash_collision_official_hacpp_l0.003.json"))
g = collections.defaultdict(list)
for r in R: g[r["dataset"]].append(r["collision_per_level"])
order = ["BungeeNeRF", "NeRF Synthetic", "Mip-NeRF360", "Tanks and Temples", "Deep Blending"]
cols = ["#2a78c6", "#e0702b", "#3a9a5b", "#8e5bb5", "#6b6b6b"]
mk = ["o", "s", "^", "D", "v"]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for ds, c, m in zip(order, cols, mk):
    y = np.mean(g[ds], axis=0)
    ax.plot(range(len(y)), y, color=c, marker=m, ms=4, lw=1.6, label=f"{ds} (n={len(g[ds])})")
ax.set_xlabel("3D hash-grid level (0 = coarsest)"); ax.set_ylabel("Collision rate (%)")
ax.set_xticks(range(12)); ax.set_ylim(0, 100); ax.grid(axis="y", color="#dddddd", lw=0.6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"/workspace/HAC-plus/paper/figures/fig_hash_collision.{ext}", dpi=200)
print("ok")
