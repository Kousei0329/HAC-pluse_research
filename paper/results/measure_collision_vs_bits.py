"""
Per-anchor relation between hash-grid collisions and coded bits (analysis 1).

For one trained checkpoint (CARL-GS or the official HAC++), compute for every coded
anchor (the anchors estimate_final_bits() codes, in the same order):
  * feat / scaling / offsets bits, from the model's own entropy modules
    (same capture as measure_entropy_calibration.py; MLPs in FP32),
  * the collision degree of its 3D hash-grid look-ups, replicating
    submodules/gridencoder/src/gridencoder.cu exactly:
        pos = x * (res - 2) + 0.5, pos_grid = floor(pos), 8 corners,
        dense index if res^3 <= hashmap_size else fast_hash (primes 1, 2654435761,
        805459861; uint32 wrap), index % hashmap_size.
    For each slot we count the distinct grid vertices (over the corners of all coded
    anchors) that map to it. An anchor's degree at a level is the mean of this count
    over its 8 corners (1 = no other vertex shares the entries it reads).
  * local density: mean distance to the 8 nearest coded anchors (normalized coords)
    and the number of coded anchors in the same finest-level cell.

Outputs a compressed .npz with the per-anchor arrays and a .json summary:
Spearman correlations (raw and partial on density), and mean feat bits per anchor
by degree quintile inside density quintiles.

Usage (HAC_env_pytorch2):
  python measure_collision_vs_bits.py --repo {carl,official} --model_path M --out_prefix P
      [--repo_dir DIR] [--causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4]
"""
import argparse, json, math, os, re, sys
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_prefix", required=True)
p.add_argument("--iteration", type=int, default=30000)
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--reno_ckpt", default=None, help="RENO pretrained ckpt (default: <repo>/submodules/reno/model/Ford/ckpt.pt)")
p.add_argument("--repo_dir", default=None)
args = p.parse_args()

REPO = args.repo_dir or ("/workspace/HAC-plus" if args.repo == "carl" else "/workspace/HAC-plus-origin")
MODEL_PATH = os.path.abspath(args.model_path)
OUT = os.path.abspath(args.out_prefix)
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, rankdata
from scene.gaussian_model import GaussianModel

cfg = eval(open(os.path.join(MODEL_PATH, "cfg_args")).read())
log2, log2_2D, n_features = 13, 15, 4
for fn in ("outputs.log", "training.log"):
    fp = os.path.join(MODEL_PATH, fn)
    if os.path.exists(fp):
        txt = open(fp, errors="ignore").read()
        for k in ("log2", "log2_2D", "n_features"):
            m = re.search(r"[ (,]" + k + r"=(\d+)", txt)
            if m:
                if k == "log2": log2 = int(m.group(1))
                elif k == "log2_2D": log2_2D = int(m.group(1))
                else: n_features = int(m.group(1))
        break
is_synth = os.path.exists(os.path.join(cfg.source_path, "transforms_train.json"))
common = dict(n_features_per_level=n_features, log2_hashmap_size=log2,
              log2_hashmap_size_2D=log2_2D, decoded_version=True, is_synthetic_nerf=is_synth)
if args.repo == "carl":
    common.update(dict(plane_fusion='concat', use_level_gate=True, use_gated_mlp=False,
                       use_spatial_context=False, use_joint_context=False,
                       use_anchor_cond_norm=True, use_causal_knn=True,
                       causal_knn_K=args.causal_knn_K,
                       causal_knn_hidden_mult=args.causal_knn_hidden_mult,
                       mlp_grid_hidden_mult=args.mlp_grid_hidden_mult,
                       use_3gmm=False, use_reno=True,
                       reno_ckpt_path=(args.reno_ckpt or os.path.join(REPO, "submodules/reno/model/Ford/ckpt.pt"))))
g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                  cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank, **common)
pc_dir = os.path.join(MODEL_PATH, "point_cloud", f"iteration_{args.iteration}")
g.load_ply_sparse_gaussian(os.path.join(pc_dir, "point_cloud.ply"))
g.load_mlp_checkpoints(os.path.join(pc_dir, "checkpoint.pth"))
g.eval()
bs = os.path.join(MODEL_PATH, "bitstreams")
g.x_bound_min = torch.load(os.path.join(bs, "x_bound_min.pkl")).cuda()
g.x_bound_max = torch.load(os.path.join(bs, "x_bound_max.pkl")).cuda()
if args.repo == "carl":
    g._exclude_anchor_cond_norm_size = True

captured = {"mix": [], "gauss": []}
def wrap_mix(mod):
    orig = mod.forward
    def f(x, *rest, Q=None, **kw):
        k = len(rest) // 3
        captured["mix"].append(dict(x=x.detach(), means=[t.detach() for t in rest[:k]],
                                    scales=[t.detach() for t in rest[k:2*k]],
                                    probs=[t.detach() for t in rest[2*k:3*k]],
                                    Q=Q.detach() if torch.is_tensor(Q) else Q))
        return orig(x, *rest, Q=Q, **kw)
    mod.forward = f
def wrap_gauss(mod):
    orig = mod.forward
    def f(x, mean, scale, Q=None, *a, **kw):
        captured["gauss"].append(dict(x=x.detach(), means=[mean.detach()], scales=[scale.detach()],
                                      probs=None, Q=Q.detach() if torch.is_tensor(Q) else Q))
        return orig(x, mean, scale, Q, *a, **kw)
    mod.forward = f
wrap_mix(g.EG_mix_prob_2)
if hasattr(g, "EG_mix_prob_3"):
    wrap_mix(g.EG_mix_prob_3)
wrap_gauss(g.entropy_gaussian)

with torch.no_grad():
    g.estimate_final_bits()
    mask_anchor = g.get_mask_anchor.to(torch.bool)[:, 0]
    anchor = g.get_anchor[mask_anchor]
    _mask = g.get_mask[mask_anchor]
    mask_tmp = _mask.repeat(1, 1, 3).view(-1, 3 * g.n_offsets).float()
    xn = ((anchor - g.x_bound_min) / (g.x_bound_max - g.x_bound_min)).float()
assert len(captured["mix"]) == 1 and len(captured["gauss"]) == 2

SQ2 = math.sqrt(2.0)
def ncdf(x, m, s):
    return 0.5 * (1 + torch.erf((x - m) / (s * SQ2)))

def elem_bits(rec, chunk=2_000_000):
    x = rec["x"]; Q = rec["Q"]
    if not torch.is_tensor(Q):
        Q = torch.full_like(x, float(Q))
    Q = Q.expand_as(x) if Q.shape != x.shape else Q
    xm = x.mean()
    x = torch.clamp(x, min=(xm - 15000 * Q), max=(xm + 15000 * Q))
    means = rec["means"]; scales = [torch.clamp(s, min=1e-9) for s in rec["scales"]]
    probs = rec["probs"] if rec["probs"] is not None else [torch.ones_like(x)]
    shape = x.shape
    flat = [t.expand(shape).reshape(-1) for t in [x, Q] + means + scales + probs]
    k = len(means); out = torch.empty(flat[0].numel(), device="cuda", dtype=torch.float64)
    for i in range(0, out.numel(), chunk):
        c = [t[i:i + chunk].double() for t in flat]
        xx, QQ = c[0], c[1]; mm, ss, pp = c[2:2+k], c[2+k:2+2*k], c[2+2*k:2+3*k]
        lo = sum(p_ * ncdf(xx - 0.5*QQ, m_, s_) for m_, s_, p_ in zip(mm, ss, pp))
        hi = sum(p_ * ncdf(xx + 0.5*QQ, m_, s_) for m_, s_, p_ in zip(mm, ss, pp))
        b = -torch.log2(torch.clamp((hi - lo).abs(), min=1e-6))
        out[i:i+chunk] = torch.nan_to_num(b, nan=0.0, posinf=0.0)
    return out.view(shape)

N = anchor.shape[0]
feat_bits = elem_bits(captured["mix"][0]).view(N, -1).sum(1).cpu().numpy()
scal_bits = elem_bits(captured["gauss"][0]).view(N, -1).sum(1).cpu().numpy()

# predicted spread and actual deviation of feat, in units of the quantization step
def feat_spread(rec):
    x = rec["x"].double(); Q = rec["Q"]
    Q = Q.double().expand_as(x) if torch.is_tensor(Q) else torch.full_like(x, float(Q))
    ps = [p_.double() for p_ in rec["probs"]]; ms = [m_.double() for m_ in rec["means"]]
    ss = [torch.clamp(s_.double(), min=1e-9) for s_ in rec["scales"]]
    mu = sum(p_ * m_ for p_, m_ in zip(ps, ms))
    var = sum(p_ * (s_ ** 2 + m_ ** 2) for p_, m_, s_ in zip(ps, ms, ss)) - mu ** 2
    sd = torch.sqrt(torch.clamp(var, min=1e-18))
    log_sd = torch.log2(sd / Q).view(N, -1).mean(1)
    dev = ((x - mu).abs() / Q).view(N, -1).mean(1)
    xmag = (x.abs() / Q).view(N, -1).mean(1)
    return log_sd.cpu().numpy(), dev.cpu().numpy(), xmag.cpu().numpy()
feat_log_sd, feat_dev, feat_mag = feat_spread(captured["mix"][0])
off_bits = (elem_bits(captured["gauss"][1]).view(N, -1) * mask_tmp.double()).sum(1).cpu().numpy()

# ---- the 3D GridEncoder of the model ----
enc3d = None
for m in g.modules():
    if type(m).__name__ == "GridEncoder" and getattr(m, "num_dim", None) == 3:
        enc3d = m; break
assert enc3d is not None
res_list = enc3d.resolutions_list.cpu().numpy().astype(np.int64)
offs = enc3d.offsets_list.cpu().numpy().astype(np.int64)
PR = np.array([1, 2654435761, 805459861], dtype=np.uint64)
M32 = np.uint64(0xFFFFFFFF)
xn_np = xn.cpu().numpy().astype(np.float32)
corners = np.array([[(c >> d) & 1 for d in range(3)] for c in range(8)], dtype=np.int64)

def level_degree(L):
    res = int(res_list[L]); hs = int(offs[L+1] - offs[L])
    pos = xn_np * np.float32(res - 2) + np.float32(0.5)
    pg = np.floor(pos).astype(np.int64)                          # [N,3]
    V = (pg[:, None, :] + corners[None]).reshape(-1, 3)          # [N*8,3]
    hashed = res ** 3 > hs
    if hashed:
        u = V.astype(np.uint64)
        h = ((u[:, 0] * PR[0]) & M32) ^ ((u[:, 1] * PR[1]) & M32) ^ ((u[:, 2] * PR[2]) & M32)
        slot = (h % np.uint64(hs)).astype(np.int64)
    else:
        slot = (V[:, 0] + V[:, 1] * res + V[:, 2] * res * res) % hs
    key = (V[:, 0] * res + V[:, 1]) * res + V[:, 2]
    uk, first = np.unique(key, return_index=True)
    cnt = np.bincount(slot[first], minlength=hs)                 # distinct vertices per slot
    deg = cnt[slot].reshape(N, 8).astype(np.float64)
    return hashed, res, hs, deg.mean(1), float((cnt[cnt > 0] > 1).mean())

levels = []
deg_finest = None; deg_hashed = np.zeros(N); n_hashed = 0
for L in range(len(res_list)):
    hashed, res, hs, d, slot_coll = level_degree(L)
    levels.append(dict(level=L, res=res, hashmap_size=hs, hashed=bool(hashed),
                       mean_degree=float(d.mean()), frac_used_slots_shared=slot_coll))
    if hashed:
        deg_hashed += d; n_hashed += 1
    if L == len(res_list) - 1:
        deg_finest = d
deg_hashed /= max(n_hashed, 1)

tree = cKDTree(xn_np.astype(np.float64))
dk, _ = tree.query(xn_np.astype(np.float64), k=9)
knn_dist = dk[:, 1:].mean(1)
res_f = int(res_list[-1])
cell = np.floor(xn_np * np.float32(res_f - 2) + np.float32(0.5)).astype(np.int64)
ck = (cell[:, 0] * res_f + cell[:, 1]) * res_f + cell[:, 2]
_, inv, cc = np.unique(ck, return_inverse=True, return_counts=True)
cell_count = cc[inv]

np.savez_compressed(OUT + ".npz", feat_bits=feat_bits.astype(np.float32), scaling_bits=scal_bits.astype(np.float32),
                    offsets_bits=off_bits.astype(np.float32), feat_log_sd=feat_log_sd.astype(np.float32),
                    feat_dev=feat_dev.astype(np.float32), feat_mag=feat_mag.astype(np.float32), deg_finest=deg_finest.astype(np.float32),
                    deg_hashed=deg_hashed.astype(np.float32), knn_dist=knn_dist.astype(np.float32),
                    cell_count=cell_count.astype(np.int32), xn=xn_np)

def partial_spearman(a, b, c):
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    def resid(y, x):
        X = np.stack([np.ones_like(x), x], 1); beta, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ beta
    return float(np.corrcoef(resid(ra, rc), resid(rb, rc))[0, 1])

def strat_table(deg, bits, dens, nq=5):
    dq = np.searchsorted(np.quantile(dens, np.linspace(0, 1, nq + 1)[1:-1]), dens)
    out = []
    for i in range(nq):
        s = dq == i
        qd = np.searchsorted(np.quantile(deg[s], np.linspace(0, 1, nq + 1)[1:-1]), deg[s])
        row = [float(bits[s][qd == j].mean()) for j in range(nq)]
        out.append(dict(density_quintile=i, n=int(s.sum()), feat_bits_by_degree_quintile=row,
                        degree_quintile_means=[float(deg[s][qd == j].mean()) for j in range(nq)],
                        spearman_deg_bits=float(spearmanr(deg[s], bits[s])[0])))
    return out

summ = dict(repo=args.repo, code_dir=REPO, model_path=MODEL_PATH, n_anchors=int(N),
            log2=log2, levels=levels,
            mean_feat_bits_per_anchor=float(feat_bits.mean()),
            mean_total_bits_per_anchor=float((feat_bits + scal_bits + off_bits).mean()))
for name, deg in (("finest", deg_finest), ("hashed_mean", deg_hashed)):
    summ[name] = dict(
        degree_mean=float(deg.mean()), degree_std=float(deg.std()),
        spearman_deg_featbits=float(spearmanr(deg, feat_bits)[0]),
        spearman_deg_totalbits=float(spearmanr(deg, feat_bits + scal_bits + off_bits)[0]),
        spearman_deg_knndist=float(spearmanr(deg, knn_dist)[0]),
        spearman_deg_featlogsd=float(spearmanr(deg, feat_log_sd)[0]),
        spearman_deg_featdev=float(spearmanr(deg, feat_dev)[0]),
        spearman_deg_featmag=float(spearmanr(deg, feat_mag)[0]),
        partial_spearman_deg_featlogsd_given_knndist=partial_spearman(deg, feat_log_sd, knn_dist),
        partial_spearman_deg_featmag_given_knndist=partial_spearman(deg, feat_mag, knn_dist),
        partial_spearman_deg_featbits_given_knndist=partial_spearman(deg, feat_bits, knn_dist),
        strat_by_knndist=strat_table(deg, feat_bits, knn_dist))
summ["spearman_knndist_featbits"] = float(spearmanr(knn_dist, feat_bits)[0])
json.dump(summ, open(OUT + ".json", "w"), indent=1)
for name in ("finest", "hashed_mean"):
    s = summ[name]
    print(f"{name:12s} deg={s['degree_mean']:.2f}±{s['degree_std']:.2f}  rho(deg,feat)={s['spearman_deg_featbits']:+.3f}  "
          f"partial|dens={s['partial_spearman_deg_featbits_given_knndist']:+.3f}  rho(deg,dens)={s['spearman_deg_knndist']:+.3f}  "
          f"rho(deg,logsd)={s['spearman_deg_featlogsd']:+.3f} p|d={s['partial_spearman_deg_featlogsd_given_knndist']:+.3f}  "
          f"rho(deg,|x|)={s['spearman_deg_featmag']:+.3f} p|d={s['partial_spearman_deg_featmag_given_knndist']:+.3f}")
print("rho(knndist,feat)=", round(summ["spearman_knndist_featbits"], 3), " N=", N)
