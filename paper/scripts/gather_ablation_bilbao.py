"""Gathers raw RD metrics for the ablation_bilbao_2026-12 batch (5 component-OFF
configs x 5 lambdas, plus ON, all trained directly on BungeeNeRF/bilbao) and
computes BD-Rate and BD-PSNR of each OFF config vs ON.

Transmission size follows the same convention used in
gather_ablation_extra_metrics.py: total_size_MB (quant_eval_int8_noacn.json,
estimated anchor bits) with the *estimated* anchor contribution replaced by the
*actual* G-PCC-coded anchor bitstream size (bitstreams/xyz_gpcc.npz), i.e.

    transmission_MB = total_size_MB - anchor_estimated_MB + gpcc_actual_MB

BD-Rate pareto/strict/bd_rate functions copied verbatim from
gather_ablation_extra_metrics.py (same project-wide convention, itself copied
from paper/results/compute_bd_rate_carlgs_vs_all.py).

BD-PSNR is a new metric added for this batch: anchor=ON, test=OFF-config,
average PSNR(test)-PSNR(anchor) over the overlapping log-rate range via PCHIP
in the rate domain (same Pareto-filtered/strict-monotonic points as BD-Rate).
Negative = OFF config worse (same direction of "worse" as BD-Rate's positive,
opposite sign convention since PSNR-higher-is-better while rate-lower-is-better).

Outputs (under paper/results/ablation_bilbao_2026-12/):
  bilbao_ablation_raw_metrics.json
  bilbao_bd_rate_vs_ON.json   (bd_rate_pct, bd_psnr_dB, psnr_overlap_dB per config)
"""
import json
import os
import re

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # paper/
REPO = os.path.dirname(ROOT)
RES = os.path.join(ROOT, "results", "ablation_bilbao_2026-12")
OUT_ROOT = os.path.join(REPO, "outputs", "experiments", "ablation_bilbao_2026-12")

LAMBDAS = [0.001, 0.002, 0.003, 0.004, 0.005]
CONFIGS = ["causal_knn_OFF", "anchor_cond_norm_OFF", "context_OFF", "levelgate_OFF", "reno_OFF"]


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


def bd_psnr(anchor, test, n=10000):
    """anchor/test: list of (rate_MB, psnr) pairs. Returns (bd_psnr_dB, overlap_dB)
    where bd_psnr_dB = mean(psnr_test - psnr_anchor) over the overlapping
    log-rate range, interpolating PSNR(log-rate) via PCHIP for each curve.
    Negative = test (OFF config) worse at matched rate."""
    if len(anchor) < 2 or len(test) < 2:
        return None, 0.0
    a, t = strict(pareto(anchor)), strict(pareto(test))
    if len(a) < 2 or len(t) < 2:
        return None, 0.0
    # a, t are (rate, psnr) pairs sorted by rate, strictly increasing psnr.
    # For PSNR-vs-log-rate interpolation we need log-rate strictly increasing too.
    ra, pa = np.log([x[0] for x in a]), np.array([x[1] for x in a])
    rt, pt = np.log([x[0] for x in t]), np.array([x[1] for x in t])
    order_a = np.argsort(ra)
    order_t = np.argsort(rt)
    ra, pa = ra[order_a], pa[order_a]
    rt, pt = rt[order_t], pt[order_t]
    lo, hi = max(ra.min(), rt.min()), min(ra.max(), rt.max())
    if lo >= hi:
        return None, 0.0
    xs = np.linspace(lo, hi, n)
    tz = getattr(np, "trapezoid", None) or np.trapz
    d = tz(PchipInterpolator(rt, pt)(xs) - PchipInterpolator(ra, pa)(xs), xs) / (hi - lo)
    return float(d), float(hi - lo)


def main():
    data = {"ON": []}
    for lam in LAMBDAS:
        p = load_point(os.path.join(OUT_ROOT, "ON", f"lambda_{lam}"), lam)
        if p:
            data["ON"].append(p)
    for cfg in CONFIGS:
        data[cfg] = []
        for lam in LAMBDAS:
            jd = os.path.join(OUT_ROOT, cfg, f"lambda_{lam}")
            p = load_point(jd, lam)
            if p:
                data[cfg].append(p)

    raw_path = os.path.join(RES, "bilbao_ablation_raw_metrics.json")
    json.dump(data, open(raw_path, "w"), indent=1)
    print(raw_path)

    on_rate_psnr = [(p["transmission_MB"], p["psnr"]) for p in data["ON"]]
    bd = {}
    for cfg in CONFIGS:
        test_rate_psnr = [(p["transmission_MB"], p["psnr"]) for p in data[cfg]]
        b, ov_rate = bd_rate(on_rate_psnr, test_rate_psnr)
        bp, ov_psnr = bd_psnr(on_rate_psnr, test_rate_psnr)
        bd[cfg] = {
            "bd_rate_pct": round(b, 2) if b is not None else None,
            "psnr_overlap_dB_for_bd_rate": round(ov_rate, 3),
            "bd_psnr_dB": round(bp, 4) if bp is not None else None,
            "psnr_overlap_dB_for_bd_psnr": round(ov_psnr, 3),
            "n_on_points": len(data["ON"]),
            "n_test_points": len(data[cfg]),
        }
    bd_path = os.path.join(RES, "bilbao_bd_rate_vs_ON.json")
    json.dump(bd, open(bd_path, "w"), indent=1)
    print(bd_path)
    print(" ON", [(p["lambda"], p["transmission_MB"], p["psnr"]) for p in data["ON"]])
    for cfg in CONFIGS:
        print(" ", cfg, bd[cfg])


if __name__ == "__main__":
    main()
