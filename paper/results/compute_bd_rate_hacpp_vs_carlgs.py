import numpy as np
from scipy.interpolate import PchipInterpolator

EPS = 1e-4

def enforce_strict_increasing_psnr(pts):
    """pts sorted by size ascending; nudges PSNR by EPS where needed to keep
    strictly increasing (required for PCHIP), for negligible (<0.01dB) ties/dips only."""
    pts = sorted(pts)
    out = [pts[0]]
    for sz, ps in pts[1:]:
        prev_ps = out[-1][1]
        if ps <= prev_ps:
            gap = prev_ps - ps
            if gap > 0.01:
                raise ValueError(f"non-negligible PSNR non-monotonicity ({gap:.4f}dB) at size={sz}, psnr={ps} after prev={out[-1]}")
            ps = prev_ps + EPS
        out.append((sz, ps))
    return out

def bd_rate_pchip(anchor, test, n=10000):
    anchor = enforce_strict_increasing_psnr(anchor)
    test = enforce_strict_increasing_psnr(test)

    psnr1 = np.array([p[1] for p in anchor])
    lr1 = np.log(np.array([p[0] for p in anchor]))
    psnr2 = np.array([p[1] for p in test])
    lr2 = np.log(np.array([p[0] for p in test]))

    f1 = PchipInterpolator(psnr1, lr1)
    f2 = PchipInterpolator(psnr2, lr2)

    min_psnr = max(psnr1.min(), psnr2.min())
    max_psnr = min(psnr1.max(), psnr2.max())
    if min_psnr >= max_psnr:
        return None, (psnr1.min(), psnr1.max()), (psnr2.min(), psnr2.max())

    xs = np.linspace(min_psnr, max_psnr, n)
    avg_lr1 = np.trapz(f1(xs), xs) / (max_psnr - min_psnr)
    avg_lr2 = np.trapz(f2(xs), xs) / (max_psnr - min_psnr)

    bd = (np.exp(avg_lr2 - avg_lr1) - 1) * 100
    return bd, (psnr1.min(), psnr1.max()), (psnr2.min(), psnr2.max())


HACPP = {
    "TT": [(4.81,24.16),(5.21,24.18),(5.89,24.21),(6.90,24.21),(8.51,24.34)],
    "DB": [(2.59,30.04),(2.92,30.17),(3.35,30.17),(3.99,30.26),(5.33,30.35)],
    "NeRF": [(0.7,32.47),(0.77,32.71),(0.87,32.97),(1.05,33.25),(1.44,33.54)],
    "Bungee": [(10.617,26.490),(11.838,26.750),(13.594,26.881),(15.984,27.088),(20.736,27.172)],
    "Mip360": [(6.993,29.004),(7.667,29.091),(8.585,29.191),(10.334,29.272),(13.477,29.271)],
}
# Re-measured 2026-12-20: INT8 MLPs, AnchorCondNorm and fine-tuned RENO weights excluded,
# anchor positions = actual RENO bitstream (see results/bd_rate_recomputed_reno_adapted.json).
CARL_GS = {
    "TT": [(4.270,24.293),(4.742,24.324),(5.360,24.376),(6.608,24.374),(8.356,24.380)],
    "DB": [(2.142,29.896),(2.505,30.130),(2.911,30.197),(3.706,30.343),(5.094,30.404)],
    "NeRF": [(0.504,31.667),(0.549,32.022),(0.679,32.588),(0.803,32.982),(1.188,33.631)],
    "Bungee": [(8.180,26.462),(9.707,26.754),(12.128,26.997),(14.977,27.202),(19.597,27.351)],
    "Mip360": [(5.327,28.977),(6.072,29.101),(7.053,29.190),(9.082,29.318),(12.437,29.537)],
}

names = {"TT":"Tanks and Temples", "DB":"Deep Blending", "NeRF":"NeRF Synthetic", "Bungee":"BungeeNeRF", "Mip360":"Mip-NeRF360"}
print(f"{'Dataset':<18} {'BD-rate(%)':>12}  {'HAC++ PSNR range':>20}  {'CARL-GS PSNR range':>22}")
results = {}
for k in HACPP:
    bd, r1, r2 = bd_rate_pchip(HACPP[k], CARL_GS[k])
    bdstr = f"{bd:+.2f}" if bd is not None else "N/A"
    print(f"{names[k]:<18} {bdstr:>12}  {str(tuple(round(x,3) for x in r1)):>20}  {str(tuple(round(x,3) for x in r2)):>22}")
    results[k] = {"name": names[k], "bd_rate_percent": round(float(bd),2),
                  "hacpp_psnr_range": [round(float(x),3) for x in r1],
                  "carlgs_psnr_range": [round(float(x),3) for x in r2],
                  "hacpp_points": HACPP[k], "carlgs_points": CARL_GS[k]}

import json
with open("/workspace/HAC-plus/paper/results/bd_rate_hacpp_vs_carlgs.json","w") as f:
    json.dump(results, f, indent=2)
print("saved json")
