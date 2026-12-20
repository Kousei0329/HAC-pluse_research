"""BD-Rate of CARL-GS (test) against each comparison method (anchor = that method).
Negative = CARL-GS needs fewer bits at equal PSNR. Curves are the ones drawn in
fig_rd_all5 (scripts/plot_fig_rd_all5.py). Points that are not Pareto-optimal
(larger size and lower PSNR than another point of the same curve) are removed
before PCHIP interpolation (HAC's highest-rate point on TT/DB)."""
import json, os
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "../scripts/plot_fig_rd_all5.py")).read()
ns = {}
# pull CURVES and CARL_GS without running the plotting code
block = src[src.index("RED = "):src.index("# single-point methods")]
exec(block, ns)
carl_block = src[src.index("CARL_GS = {"):]
carl_block = carl_block[:carl_block.index("}\n") + 2]
exec(carl_block, ns)
CURVES, CARL = ns["CURVES"], ns["CARL_GS"]

def pareto(pts):
    pts = sorted(pts)
    return [p for p in pts if not any(q[0] <= p[0] and q[1] > p[1] + 0.01 for q in pts if q != p)]

def strict(pts, eps=1e-4):
    out = [pts[0]]
    for s, p in pts[1:]:
        if p <= out[-1][1]:
            assert out[-1][1] - p <= 0.01, pts
            p = out[-1][1] + eps
        out.append((s, p))
    return out

def bd_rate(anchor, test, n=10000):
    a, t = strict(pareto(anchor)), strict(pareto(test))
    p1, r1 = np.array([x[1] for x in a]), np.log([x[0] for x in a])
    p2, r2 = np.array([x[1] for x in t]), np.log([x[0] for x in t])
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if lo >= hi:
        return None, 0.0
    xs = np.linspace(lo, hi, n)
    tz = getattr(np, "trapezoid", None) or np.trapz
    d = tz(PchipInterpolator(p2, r2)(xs) - PchipInterpolator(p1, r1)(xs), xs) / (hi - lo)
    return float((np.exp(d) - 1) * 100), float(hi - lo)

res = {}
for ds, curves in CURVES.items():
    for _, _, name, pts in curves:
        bd, ov = bd_rate(pts, CARL[ds])
        res.setdefault(name, {})[ds] = dict(bd_rate=None if bd is None else round(bd, 2),
                                            psnr_overlap_dB=round(ov, 3), n_points=len(pts))
json.dump(res, open(os.path.join(HERE, "bd_rate_carlgs_vs_all.json"), "w"), indent=1)
for m, v in res.items():
    print(m, {k: (x["bd_rate"], x["psnr_overlap_dB"]) for k, x in v.items()})
