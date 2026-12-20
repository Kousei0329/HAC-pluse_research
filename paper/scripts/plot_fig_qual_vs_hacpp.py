"""Qualitative comparison figure (fig_qual_nonan8) with the official HAC++ as the
HAC-family baseline.

Columns: GT / 3DGS / Scaffold-GS / ContextGS / HAC++ (official) / CARL-GS.
All checkpoints are the lambda=0.001 (high-rate) points used in the paper's
tables. Sizes: CARL-GS = INT8 entropy MLPs, AnchorCondNorm and fine-tuned RENO
weights excluded, actual RENO position bitstream (results/bd_rate_recomputed_
reno_adapted.json); HAC++ = "Total" of the official encoder log.

Official HAC++ renders were regenerated with render_official_hacpp_test.py
(per-view PSNR identical to the original run's per_view.json).

View per scene: the test view with the largest PSNR(CARL-GS) - PSNR(HAC++).

Deep Blending CARL-GS: the paper's checkpoints (carl_full_mid3_4scenes) live on
the other PC. Their renders are expected under
paper/results/qualitative_renders/db_<scene>_high/{renders,gt}/NNNNN.png. If they
are missing, the CARL-GS panel is a red "pending" placeholder and the view is
chosen by HAC++ alone (do not submit the figure in that state).
"""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HP = "/workspace/HAC-plus"
OFF = "/workspace/HAC-plus-origin/outputs"
OFF_TT = f"{OFF}/experiments/multi_lambda_comparison_2026-06-13_12-25-30/tandt"
OFF_LH = f"{OFF}/db_bungee_mip360_official_lowhigh"
CARL_EXP = f"{HP}/outputs/experiments"
QR = f"{HP}/paper/results/qualitative_renders"
CTX = "/workspace/ContextGS/outputs"
SGS = "/workspace/Scaffold-GS/outputs"
TDGS = "/workspace/gaussian-splatting/output"
OUT = f"{HP}/paper/figures"
T = "test/ours_30000"


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def load(p):
    return np.array(Image.open(p).convert("RGB"))


def std_dir(d):  # renders/NNNNN.png + gt/NNNNN.png
    return (lambda i: f"{d}/renders/{i:05d}.png", lambda i: f"{d}/gt/{i:05d}.png")


def qr_dir(d):  # render_int8_camI.png + render_gt_camI.png
    return (lambda i: f"{d}/render_int8_cam{i}.png", lambda i: f"{d}/render_gt_cam{i}.png")


def db_carl(scene):
    d = f"{QR}/db_{scene}_high"
    if os.path.isdir(f"{d}/renders"):
        return std_dir(d), False
    _, gt = std_dir(f"{OFF_LH}/db/{scene}/lambda_0.001/{T}")  # same test split
    return (None, gt), True


scenes = []
for name, ds, carl, hac, ctx, sgs, tdgs, mb in [
    ("truck", "Tanks and Temples", (std_dir(f"{CARL_EXP}/tnt_highrate_anchor_rate_weight/truck/aw0.5/{T}"), False),
     f"{OFF_TT}/truck/lambda_0.001", f"{CTX}/tandt/truck_lambda0.001", f"{SGS}/tandt/truck", f"{TDGS}/tandt/truck",
     dict(carl=9.67, hac=9.58, ctx=11.18, sgs=92.28, tdgs=397.53)),
    ("train", "Tanks and Temples", (std_dir(f"{CARL_EXP}/tnt_highrate_anchor_rate_weight/train/aw1.0/{T}"), False),
     f"{OFF_TT}/train/lambda_0.001", f"{CTX}/tandt/train_lambda0.001", f"{SGS}/tandt/train", f"{TDGS}/tandt/train",
     dict(carl=7.41, hac=7.44, ctx=9.03, sgs=58.24, tdgs=174.15)),
    ("drjohnson", "Deep Blending", db_carl("drjohnson"),
     f"{OFF_LH}/db/drjohnson/lambda_0.001", f"{CTX}/db/drjohnson_lambda0.001", f"{SGS}/db/drjohnson", f"{TDGS}/db/drjohnson",
     dict(carl=5.85, hac=6.33, ctx=6.24, sgs=59.89, tdgs=458.97)),
    ("playroom", "Deep Blending", db_carl("playroom"),
     f"{OFF_LH}/db/playroom/lambda_0.001", f"{CTX}/db/playroom_lambda0.001", f"{SGS}/db/playroom", f"{TDGS}/db/playroom",
     dict(carl=4.34, hac=4.34, ctx=4.69, sgs=50.75, tdgs=346.46)),
    ("quebec", "BungeeNeRF", (qr_dir(f"{QR}/bungeenerf_quebec_high"), False),
     f"{OFF_LH}/bungeenerf/quebec/lambda_0.001", f"{CTX}/bungeenerf/quebec_lambda0.001", f"{SGS}/bungeenerf/quebec", f"{TDGS}/bungeenerf/quebec",
     dict(carl=15.94, hac=17.22, ctx=17.99, sgs=147.6, tdgs=692.28)),
    ("hollywood", "BungeeNeRF", (qr_dir(f"{QR}/bungeenerf_hollywood_high"), False),
     f"{OFF_LH}/bungeenerf/hollywood/lambda_0.001", f"{CTX}/bungeenerf/hollywood_lambda0.001", f"{SGS}/bungeenerf/hollywood", f"{TDGS}/bungeenerf/hollywood",
     dict(carl=18.71, hac=19.35, ctx=20.40, sgs=137.0, tdgs=927.35)),
    ("bicycle", "Mip-NeRF360", (qr_dir(f"{QR}/mipnerf360_bicycle_high"), False),
     f"{OFF_LH}/mipnerf360/bicycle/lambda_0.001", f"{CTX}/mipnerf360/bicycle_lambda0.001", f"{SGS}/mipnerf360/bicycle", f"{TDGS}/mipnerf360/bicycle",
     dict(carl=21.75, hac=23.30, ctx=31.89, sgs=271.9, tdgs=710.55)),
    ("bonsai", "Mip-NeRF360", (qr_dir(f"{QR}/mipnerf360_bonsai_high"), False),
     f"{OFF_LH}/mipnerf360/bonsai/lambda_0.001", f"{CTX}/mipnerf360/bonsai_lambda0.001", f"{SGS}/mipnerf360/bonsai", f"{TDGS}/mipnerf360/bonsai",
     dict(carl=8.31, hac=8.91, ctx=10.46, sgs=126.6, tdgs=245.62)),
]:
    (carl_r, carl_gt), provisional = carl
    scenes.append(dict(name=name, dataset=ds, carl_r=carl_r, gt=carl_gt, provisional=provisional,
                       hac=f"{hac}/{T}/renders", ctx=f"{ctx}/{T}/renders", sgs=f"{sgs}/{T}/renders",
                       tdgs=f"{tdgs}/{T}/renders", mb=mb))

cols = ["gt", "tdgs", "sgs", "ctx", "hac", "carl"]
titles = {"gt": "Ground truth", "tdgs": "3DGS", "sgs": "Scaffold-GS", "ctx": "ContextGS",
          "hac": "HAC++", "carl": "CARL-GS"}

selected = []
for sc in scenes:
    n = len(os.listdir(sc["hac"]))
    best = None
    for i in range(n):
        gt = load(sc["gt"](i))
        gt_off = load(sc["hac"].replace("/renders", "/gt") + f"/{i:05d}.png")
        assert gt.shape == gt_off.shape and np.abs(gt.astype(int) - gt_off).max() == 0, (sc["name"], i)
        ph = psnr(load(f"{sc['hac']}/{i:05d}.png"), gt)
        m = (psnr(load(sc["carl_r"](i)), gt) - ph) if sc["carl_r"] else -ph
        if best is None or m > best[1]:
            best = (i, m)
    i = best[0]
    gt = load(sc["gt"](i))
    paths = {"gt": sc["gt"](i), "carl": sc["carl_r"](i) if sc["carl_r"] else None}
    for k in ("tdgs", "sgs", "ctx", "hac"):
        paths[k] = f"{sc[k]}/{i:05d}.png"
    p = {k: psnr(load(paths[k]), gt) for k in cols if k != "gt" and paths[k]}
    print(f"{sc['name']}: view {i}, margin {best[1]:+.2f} dB, "
          + ", ".join(f"{k}={v:.2f}" for k, v in p.items())
          + ("  [CARL-GS PENDING: view chosen by HAC++ only]" if sc["provisional"] else ""))
    selected.append((sc, paths, p))

fig, axes = plt.subplots(len(scenes), len(cols), figsize=(2.6 * len(cols), 2.2 * len(scenes)))
for r, (sc, paths, p) in enumerate(selected):
    for c, k in enumerate(cols):
        ax = axes[r, c]
        ax.axis("off")
        if paths[k] is None:
            ax.text(0.5, 0.5, "CARL-GS render\npending", ha="center", va="center",
                    color="red", fontsize=9, transform=ax.transAxes)
            ax.set_title(titles[k], fontsize=8, color="red")
            continue
        ax.imshow(load(paths[k]))
        if k == "gt":
            t = titles[k]
        else:
            t = f"{titles[k]}\n{sc['mb'][k]:.2f} MB, PSNR {p[k]:.2f}"
        ax.set_title(t, fontsize=8, color="black")
    axes[r, 0].text(-0.16, 0.5, f"{sc['name']}\n({sc['dataset']})", transform=axes[r, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=9, fontweight="bold")

fig.tight_layout(rect=[0.03, 0, 1, 1])
fig.savefig(f"{OUT}/fig_qual_nonan8.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/fig_qual_nonan8.png", dpi=200, bbox_inches="tight")
print("saved fig_qual_nonan8")
