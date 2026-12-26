"""Gather HAC++ official hash-table-size ablation (rome, 依頼12) into raw metrics + BD-Rate.

Reads outputs.log's "Encoded sizes in MB" line and point_cloud.ply anchor counts for each
log2 x lambda run, then computes BD-Rate of log2=15 and log2=17 vs. log2=13 (baseline),
both for total transmission size and for the feat attribute alone. pareto/strict/bd_rate
are copied verbatim from paper/results/compute_bd_rate_carlgs_vs_all.py.
"""
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, "/workspace")
import analyze_hash_collisions as A  # noqa: E402

ROOT = "/workspace/hacpp_official/outputs/hash_size_rome_2026-12"
LOG2S = (13, 15, 17)
LAMBDAS = ("0.001", "0.003", "0.005")
OUT_DIR = "/workspace/paper/results/hash_size_rome_2026-12/hacpp"


def pareto(pts):
    pts = sorted(pts)
    return [p for p in pts if not any(q[0] <= p[0] and q[1] > p[1] + 0.01 for q in pts if q != p)]


def strict(pts, eps=1e-4):
    out = [pts[0]]
    for s, p in pts[1:]:
        if p <= out[-1][1]:
            p = out[-1][1] + eps
        out.append((s, p))
    return out


def bd_rate(anchor, test, n=10000):
    if len(anchor) < 2 or len(test) < 2:
        return None, 0.0
    a, t = strict(pareto(anchor)), strict(pareto(test))
    if len(a) < 2 or len(t) < 2:
        return None, 0.0
    p1, r1 = np.array([x[1] for x in a]), np.log([x[0] for x in a])
    p2, r2 = np.array([x[1] for x in t]), np.log([x[0] for x in t])
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if lo >= hi:
        return None, 0.0
    xs = np.linspace(lo, hi, n)
    tz = getattr(np, "trapezoid", None) or np.trapz
    d = tz(PchipInterpolator(p2, r2)(xs) - PchipInterpolator(p1, r1)(xs), xs) / (hi - lo)
    return float((np.exp(d) - 1) * 100), float(hi - lo)


def parse_encoded_sizes(outputs_log_path):
    text = open(outputs_log_path, errors="ignore").read()
    m = re.search(r"Encoded sizes in MB:\s*(.+)", text)
    assert m, outputs_log_path
    parts = m.group(1).split(",")
    sizes = {}
    for part in parts:
        part = part.strip()
        mm = re.match(r"([A-Za-z]+) ([\d.]+)", part)
        if mm:
            sizes[mm.group(1)] = float(mm.group(2))
    return sizes


def parse_test_metrics(outputs_log_path):
    text = open(outputs_log_path, errors="ignore").read()
    lines = [l for l in text.splitlines() if "Evaluating test" in l]
    assert lines, outputs_log_path
    m = re.search(r"L1 ([\d.eE+-]+) PSNR ([\d.eE+-]+) ssim ([\d.eE+-]+) lpips ([\d.eE+-]+)", lines[-1])
    assert m, lines[-1]
    return dict(l1=float(m.group(1)), psnr=float(m.group(2)), ssim=float(m.group(3)), lpips=float(m.group(4)))


def n_anchors(run_dir):
    plys = sorted(glob.glob(f"{run_dir}/point_cloud/*/point_cloud.ply"))
    assert plys, run_dir
    return len(A.load_anchors(plys[-1]))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    points = {l2: [] for l2 in LOG2S}
    for l2 in LOG2S:
        for lam in LAMBDAS:
            run_dir = f"{ROOT}/log2_{l2}/lambda_{lam}"
            sizes = parse_encoded_sizes(f"{run_dir}/outputs.log")
            metrics = parse_test_metrics(f"{run_dir}/outputs.log")
            pt = dict(log2=l2, lam=float(lam), n_anchors=n_anchors(run_dir),
                      total_MB=sizes["Total"], anchor_MB=sizes["anchor"], feat_MB=sizes["feat"],
                      scaling_MB=sizes["scaling"], offsets_MB=sizes["offsets"], hash_MB=sizes["hash"],
                      masks_MB=sizes["masks"], mlps_MB=sizes["MLPs"],
                      psnr=metrics["psnr"], ssim=metrics["ssim"], lpips=metrics["lpips"])
            points[l2].append(pt)
        points[l2].sort(key=lambda p: p["lam"])

    with open(f"{OUT_DIR}/hash_size_rome_hacpp_raw_metrics.json", "w") as f:
        json.dump(points, f, indent=1)

    bd = {}
    for l2 in (15, 17):
        total_anchor = [(p["total_MB"], p["psnr"]) for p in points[13]]
        total_test = [(p["total_MB"], p["psnr"]) for p in points[l2]]
        feat_anchor = [(p["feat_MB"], p["psnr"]) for p in points[13]]
        feat_test = [(p["feat_MB"], p["psnr"]) for p in points[l2]]
        bd_total, ov_total = bd_rate(total_anchor, total_test)
        bd_feat, ov_feat = bd_rate(feat_anchor, feat_test)
        bd[f"log2_{l2}_vs_log2_13"] = dict(
            bd_rate_total_pct=None if bd_total is None else round(bd_total, 2),
            psnr_overlap_total_dB=round(ov_total, 3),
            bd_rate_feat_pct=None if bd_feat is None else round(bd_feat, 2),
            psnr_overlap_feat_dB=round(ov_feat, 3),
        )
    with open(f"{OUT_DIR}/hash_size_rome_hacpp_bd_rate_vs_log2_13.json", "w") as f:
        json.dump(bd, f, indent=1)

    for l2 in LOG2S:
        for p in points[l2]:
            print(l2, p)
    print()
    print("BD-Rate vs log2=13:", json.dumps(bd, indent=1))


if __name__ == "__main__":
    main()
