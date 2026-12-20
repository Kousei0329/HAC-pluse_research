"""Figures for entropy-model calibration: (b) normalized residual z vs N(0,1), (c) randomized PIT vs U(0,1).
Data: entropy_calibration_summary.json (dataset means over paired scenes, lambda=0.003, FP32 MLPs)."""
import json, math, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = json.load(open("entropy_calibration_summary.json"))
COL = {"official": "#257de0", "carl": "#f47230"}
LAB = {"official": "HAC++ (official)", "carl": "CARL-GS"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
ATTR = ["feat", "scaling", "offsets"]
def setup(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for kind in ("z", "pit"):
    fig, axes = plt.subplots(3, len(S), figsize=(3.0 * len(S), 7.2), sharex=True)
    for j, (d, v) in enumerate(S.items()):
        for i, a in enumerate(ATTR):
            ax = axes[i, j]; setup(ax)
            if kind == "z":
                nb = len(v["carl"][a]["hist_z"]); w = 10 / nb
                xs = [-5 + w * (k + .5) for k in range(nb)]
                ref = [w * math.exp(-x * x / 2) / math.sqrt(2 * math.pi) for x in xs]
                ax.plot(xs, ref, color=INK2, lw=1.2, ls="--", label="N(0,1) (ideal)")
                ax.set_xlim(-4.5, 4.5)
            else:
                nb = len(v["carl"][a]["hist_pit"]); w = 1 / nb
                xs = [w * (k + .5) for k in range(nb)]
                ax.axhline(1.0, color=INK2, lw=1.2, ls="--", label="U(0,1) (ideal)")
            for r in ("official", "carl"):
                h = v[r][a]["hist_z" if kind == "z" else "hist_pit"]
                y = h if kind == "z" else [p * nb for p in h]
                ax.plot(xs, y, color=COL[r], lw=2, label=LAB[r])
                k = "kl_z_vs_normal_nats" if kind == "z" else "kl_pit_vs_uniform_nats"
            ax.text(0.02, 0.97, "KL  " + "  ".join(f"{LAB[r].split()[0]} {v[r][a][k2]:.3f}" for r in ("official", "carl")
                    for k2 in ["kl_z_vs_normal_nats" if kind == "z" else "kl_pit_vs_uniform_nats"]),
                    transform=ax.transAxes, fontsize=7, color=INK, va="top")
            if i == 0: ax.set_title(f"{d} (n={len(v['scenes'])})", fontsize=10, color=INK)
            if j == 0: ax.set_ylabel(a + ("\nprob. per bin" if kind == "z" else "\ndensity"), fontsize=9, color=INK)
            if i == 2: ax.set_xlabel("normalized residual z = Φ⁻¹(PIT)" if kind == "z" else "randomized PIT", fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"entropy_calibration_{kind}.png", dpi=150); fig.savefig(f"entropy_calibration_{kind}.pdf")
print("ok")
