"""Gathers raw RD metrics for the ablation_extra_2026-12 batch (5 component-OFF
configs x garden/lego x 5 lambdas) plus ON references, and computes BD-Rate of
each OFF config vs ON for both scenes.

Transmission size follows the same convention already used for
lego_ablation_raw_metrics.json: total_size_MB (quant_eval_int8_noacn.json,
estimated anchor bits) with the *estimated* anchor contribution replaced by the
*actual* G-PCC-coded anchor bitstream size (bitstreams/xyz_gpcc.npz), i.e.

    transmission_MB = total_size_MB - anchor_estimated_MB + gpcc_actual_MB

This was verified to reproduce the existing lego_ablation_raw_metrics.json
(ON / levelgate_OFF / causal_knn_OFF) exactly before being used to add the
three new configs (context_OFF, anchor_cond_norm_OFF, reno_OFF) and the new
garden scene.

Outputs (under paper/results/ablation_extra_2026-12/):
  lego_ablation_raw_metrics.json   (extended to 5 OFF configs)
  lego_bd_rate_vs_ON.json          (extended to 5 OFF configs)
  garden_ablation_raw_metrics.json (new; ON has only 1 point, lambda=0.003)
  garden_bd_rate_vs_ON.json        (new; BD-Rate not computable, see note)

BD-Rate pareto/strict/bd_rate functions copied from
paper/results/compute_bd_rate_carlgs_vs_all.py (same project-wide convention).
"""
import json
import os
import re

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # paper/
REPO = os.path.dirname(ROOT)
RES = os.path.join(ROOT, "results", "ablation_extra_2026-12")

LAMBDAS = [0.001, 0.002, 0.003, 0.004, 0.005]
CONFIGS = ["levelgate_OFF", "causal_knn_OFF", "context_OFF", "anchor_cond_norm_OFF", "reno_OFF"]

SCENES = {
    "garden": dict(ds="mipnerf360", scene="garden",
                   on_dir=os.path.join(REPO, "outputs/experiments/carl_retrain_bungee_mip360_2026-12/mipnerf360/garden")),
    "lego": dict(ds="nerf_synthetic", scene="lego",
                 on_dir=os.path.join(REPO, "outputs/experiments/carl_full_mid3_4scenes/nerf_synthetic/lego")),
}


def parse_bits_log(log):
    d = {}
    for m in re.finditer(r"([A-Za-z]+) ([\d.]+)", log.split("Estimated sizes in MB:")[1]):
        d[m.group(1)] = float(m.group(2))
    return d


def gpcc_actual_mb(job_dir):
    p = os.path.join(job_dir, "bitstreams", "xyz_gpcc.npz")
    return os.path.getsize(p) / 1048576.0 if os.path.exists(p) else None


def load_point(job_dir, lam):
    qpath = os.path.join(job_dir, "quant_eval_int8_noacn.json")
    if not os.path.exists(qpath):
        return None
    q = json.load(open(qpath))
    bits = parse_bits_log(q["estimate_final_bits_log"])
    anchor_est = bits.get("anchor", 0.0)
    gpcc = gpcc_actual_mb(job_dir)
    total = q["total_size_MB"]
    transmission = total - anchor_est + gpcc if gpcc is not None else None
    return {
        "lambda": lam,
        "psnr": q["psnr"], "ssim": q["ssim"], "lpips": q["lpips"],
        "total_size_MB": round(total, 4),
        "anchor_est_MB": round(anchor_est, 4),
        "gpcc_actual_MB": round(gpcc, 4) if gpcc is not None else None,
        "transmission_MB": round(transmission, 4) if transmission is not None else None,
        "feat_MB": round(bits.get("feat", 0.0), 4),
        "scaling_MB": round(bits.get("scaling", 0.0), 4),
        "offsets_MB": round(bits.get("offsets", 0.0), 4),
        "hash_MB": round(bits.get("hash", 0.0), 4),
        "masks_MB": round(bits.get("masks", 0.0), 4),
        "mlps_MB": round(bits.get("MLPs", q["mlp_size_MB"]), 4),
    }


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


def main():
    for scene_key, info in SCENES.items():
        data = {"ON": []}
        for lam in LAMBDAS:
            p = load_point(os.path.join(info["on_dir"], f"lambda_{lam}"), lam)
            if p:
                data["ON"].append(p)
        for cfg in CONFIGS:
            data[cfg] = []
            for lam in LAMBDAS:
                jd = os.path.join(REPO, "outputs/experiments/ablation_extra_2026-12",
                                   info["ds"], info["scene"], cfg, f"lambda_{lam}")
                p = load_point(jd, lam)
                if p:
                    data[cfg].append(p)

        raw_path = os.path.join(RES, f"{scene_key}_ablation_raw_metrics.json")
        json.dump(data, open(raw_path, "w"), indent=1)
        print(raw_path)

        on_pts = [(p["transmission_MB"], p["psnr"]) for p in data["ON"]]
        bd = {}
        for cfg in CONFIGS:
            test_pts = [(p["transmission_MB"], p["psnr"]) for p in data[cfg]]
            b, ov = bd_rate(on_pts, test_pts)
            bd[cfg] = {"bd_rate_pct": round(b, 2) if b is not None else None,
                       "psnr_overlap_dB": round(ov, 3),
                       "note": None if b is not None else
                       f"BD-Rate not computable: ON has only {len(on_pts)} point(s) for {scene_key}"}
        bd_path = os.path.join(RES, f"{scene_key}_bd_rate_vs_ON.json")
        json.dump(bd, open(bd_path, "w"), indent=1)
        print(bd_path)
        for cfg in CONFIGS:
            print(" ", scene_key, cfg, bd[cfg])


if __name__ == "__main__":
    main()
