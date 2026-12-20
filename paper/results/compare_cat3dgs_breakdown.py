"""
Size breakdown of CAT-3DGS vs CARL-GS vs official HAC++ at matched PSNR,
on the scenes for which a local CAT-3DGS run exists
(/workspace/CAT-3DGS/output_result, lambda=0.002, 40k iterations).

CARL-GS (INT8, AnchorCondNorm excluded -- same convention as the paper) and
official HAC++ (actual encoded sizes from outputs.log) are each linearly
interpolated in PSNR between their two lambda points that bracket CAT-3DGS's
PSNR. Components are mapped to a common set:
  position  = anchor coordinates (CARL: RENO bytes; HAC++: G-PCC; CAT: as reported)
  feat, scaling, offsets, masks
  context   = hash grid (CARL/HAC++) or triplane (CAT)
  mlps      = MLP weights
"""
import json, re, os, glob

CAT = "/workspace/CAT-3DGS"
CARL = "/workspace/HAC-plus/outputs/experiments"
OFF = "/workspace/HAC-plus-origin/outputs"
PARTB = "/tmp/claude-0/-workspace/e4461838-3043-4625-82c4-cd265c4c5a41/scratchpad/carl_on_partb_db_nf_full5pt.json"
LAMS = ["0.001", "0.002", "0.003", "0.004", "0.005"]

def parse_est(log):
    m = re.search(r"anchor ([\d.]+), feat ([\d.]+), scaling ([\d.]+), offsets ([\d.]+), hash ([\d.]+), masks ([\d.]+), MLPs ([\d.]+), Total ([\d.]+)", log)
    a, f, s, o, h, mk, mlp, tot = map(float, m.groups())
    return dict(position=a, feat=f, scaling=s, offsets=o, context=h, masks=mk, mlps=mlp, total=tot)

def cat_point(ds, sc):
    lines = open(f"{CAT}/output_result/{ds}/{sc}.txt").read().split("\n")
    v = lines[1].split()
    # lmbda size psnr ssim lpips anchor total_feat feat0-3 scaling offsets masks MLPs triplane
    v = list(map(float, v))
    return dict(psnr=v[2], position=v[5], feat=v[6], scaling=v[11], offsets=v[12], masks=v[13],
                mlps=v[14], context=v[15], total=v[1], ssim=v[3], lpips=v[4])

def carl_points(key, sc):
    pts = []
    if key == "truck":
        dirs = {"0.001": f"{CARL}/tnt_highrate_anchor_rate_weight/truck/aw0.5",
                "0.005": f"{CARL}/tnt_lowrate_anchor_rate_weight2/truck/aw0.5"}
        for l in ("0.002", "0.003", "0.004"):
            dirs[l] = f"{CARL}/fullmodel_lambda_sweep_aw0.5_truck/lambda_{l}"
        for l in LAMS:
            j = json.load(open(f"{dirs[l]}/quant_eval_int8.json"))
            d = parse_est(j["estimate_final_bits_log"]); d["psnr"] = j["psnr"]; d["lam"] = l
            pts.append(d)
    else:
        pb = json.load(open(PARTB))["per_scene"]
        for l in LAMS:
            k = f"{key}/{sc}/lambda_{l}"
            if k not in pb: continue
            e = pb[k]["int8_noacn"]
            d = parse_est(e["estimate_final_bits_log"]); d["psnr"] = e["psnr"]; d["lam"] = l
            pts.append(d)
    return pts

def off_points(ds, sc):
    if ds == "tnt":
        cands = {l: f"{OFF}/experiments/multi_lambda_comparison_2026-06-13_12-25-30/tandt/{sc}/lambda_{l}" for l in LAMS}
    elif ds == "db":
        cands = {l: f"{OFF}/db_midlambda_official/db/{sc}/lambda_{l}" for l in ("0.002", "0.003", "0.004")}
        cands.update({l: f"{OFF}/db_bungee_mip360_official_lowhigh/db/{sc}/lambda_{l}" for l in ("0.001", "0.005")})
    else:
        cands = {l: f"{OFF}/nerf_synthetic_midlambda_official/{sc}/lambda_{l}" for l in ("0.002", "0.003", "0.004")}
        cands.update({l: f"{OFF}/nerf_synthetic_official_lowhigh/{sc}/lambda_{l}" for l in ("0.001", "0.005")})
    pts = []
    for l in LAMS:
        d = cands.get(l)
        if not d or not os.path.exists(f"{d}/outputs.log"): continue
        log = open(f"{d}/outputs.log", errors="ignore").read()
        m = re.findall(r"Encoded sizes in MB: anchor ([\d.]+), feat ([\d.]+), scaling ([\d.]+), offsets ([\d.]+), hash ([\d.]+), masks ([\d.]+), MLPs ([\d.]+), Total ([\d.]+)", log)
        if not m: continue
        a, f, s, o, h, mk, mlp, tot = map(float, m[-1])
        r = json.load(open(f"{d}/results.json"))
        psnr = list(r.values())[0]["PSNR"]
        pts.append(dict(position=a, feat=f, scaling=s, offsets=o, context=h, masks=mk, mlps=mlp, total=tot, psnr=psnr, lam=l))
    return pts

def interp(pts, psnr):
    ps = sorted(pts, key=lambda d: d["psnr"])
    for a, b in zip(ps, ps[1:]):
        if a["psnr"] <= psnr <= b["psnr"]:
            t = (psnr - a["psnr"]) / (b["psnr"] - a["psnr"])
            out = {k: a[k] + t * (b[k] - a[k]) for k in a if k not in ("lam",)}
            out["bracket"] = f"{a['lam']}-{b['lam']}"
            return out
    return {"out_of_range": [round(p["psnr"], 3) for p in ps]}

scenes = [("tnt", "truck", "truck"), ("db", "db", "drjohnson"), ("db", "db", "playroom"),
          ("nerf_synthetic", "nerf_synthetic", "hotdog"), ("nerf_synthetic", "nerf_synthetic", "ship")]
res = {}
for ds, key, sc in scenes:
    c = cat_point(ds, sc)
    carl = interp(carl_points(key, sc), c["psnr"])
    off = interp(off_points(ds, sc), c["psnr"])
    res[sc] = dict(cat3dgs=c, carl_int8_noacn=carl, hacpp_official=off)
json.dump(res, open("/workspace/HAC-plus/paper/results/cat3dgs_breakdown_matched_psnr.json", "w"), indent=1)
comps = ["position", "feat", "scaling", "offsets", "masks", "context", "mlps", "total"]
for sc, r in res.items():
    print(f"\n== {sc}  (CAT-3DGS PSNR {r['cat3dgs']['psnr']:.3f})")
    print("method     " + " ".join(f"{k:>8s}" for k in comps) + "  bracket")
    for name, d in (("CAT-3DGS", r["cat3dgs"]), ("CARL-GS", r["carl_int8_noacn"]), ("HAC++", r["hacpp_official"])):
        if "out_of_range" in d:
            print(f"{name:10s} out of PSNR range {d['out_of_range']}"); continue
        print(f"{name:10s} " + " ".join(f"{d[k]:8.3f}" for k in comps) + "  " + d.get("bracket", ""))
