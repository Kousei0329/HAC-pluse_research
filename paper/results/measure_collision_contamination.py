"""
Collision-induced context contamination, level by level (HAC++ / CARL-GS checkpoint).

For each level L of the 3D hash grid, find "colliding pairs": two coded anchors whose
dominant corner (largest trilinear weight) at level L maps to the same hash slot through
DIFFERENT grid vertices, and that are far apart in space (> --min_dist of the normalized
scene extent), so that their content is unrelated. Random far pairs (same distance
filter) serve as the reference.

For both pair sets we report the mean Pearson correlation (vectors centred by the global
per-dimension mean) of:
  * the level-L hash feature (what the entropy model sees from level L),
  * the actual anchor feature (what is coded),
  * the predicted feat mean of the entropy model (mixture mean),
  * the predicted feat spread (log2 sd / Q).
Excess = colliding - random. If collisions contaminate the context, the level-L hash
features and the predicted means of colliding pairs are more alike than random pairs,
while the actual features are not.

Usage (HAC_env_pytorch2):
  python measure_collision_contamination.py --repo {carl,official} --model_path M --out_json J
      [--repo_dir DIR] [--n_pairs 20000] [--min_dist 0.05]
"""
import argparse, json, math, os, re, sys
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--iteration", type=int, default=30000)
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--reno_ckpt", default=None, help="RENO pretrained ckpt (default: <repo>/submodules/reno/model/Ford/ckpt.pt)")
p.add_argument("--repo_dir", default=None)
p.add_argument("--n_pairs", type=int, default=20000)
p.add_argument("--min_dist", type=float, default=0.05)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

REPO = args.repo_dir or ("/workspace/HAC-plus" if args.repo == "carl" else "/workspace/HAC-plus-origin")
MODEL_PATH = os.path.abspath(args.model_path)
OUT = os.path.abspath(args.out_json)
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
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

captured = []
orig = g.EG_mix_prob_2.forward
def f(x, *rest, Q=None, **kw):
    k = len(rest) // 3
    captured.append(dict(x=x.detach(), means=[t.detach() for t in rest[:k]],
                         scales=[t.detach() for t in rest[k:2*k]],
                         probs=[t.detach() for t in rest[2*k:3*k]],
                         Q=Q.detach() if torch.is_tensor(Q) else Q))
    return orig(x, *rest, Q=Q, **kw)
g.EG_mix_prob_2.forward = f

enc3d = None
for m in g.modules():
    if type(m).__name__ == "GridEncoder" and getattr(m, "num_dim", None) == 3:
        enc3d = m; break
assert enc3d is not None

with torch.no_grad():
    g.estimate_final_bits()
    mask_anchor = g.get_mask_anchor.to(torch.bool)[:, 0]
    anchor = g.get_anchor[mask_anchor]
    xn = ((anchor - g.x_bound_min) / (g.x_bound_max - g.x_bound_min)).float().contiguous()
    hf = torch.cat([enc3d(xn[i:i + 200000]) for i in range(0, xn.shape[0], 200000)], 0)  # [N, L*F]
assert len(captured) == 1
rec = captured[0]
N = anchor.shape[0]
x = rec["x"].double()
Q = rec["Q"].double().expand_as(x) if torch.is_tensor(rec["Q"]) else torch.full_like(x, float(rec["Q"]))
ps = [t.double() for t in rec["probs"]]; ms = [t.double() for t in rec["means"]]
ss = [torch.clamp(t.double(), min=1e-9) for t in rec["scales"]]
mu = sum(a * b for a, b in zip(ps, ms))
var = sum(a * (s_ ** 2 + m_ ** 2) for a, m_, s_ in zip(ps, ms, ss)) - mu ** 2
logsd = torch.log2(torch.sqrt(torch.clamp(var, min=1e-18)) / Q)

res_list = enc3d.resolutions_list.cpu().numpy().astype(np.int64)
offs = enc3d.offsets_list.cpu().numpy().astype(np.int64)
nL = len(res_list); F = hf.shape[1] // nL
PR = np.array([1, 2654435761, 805459861], dtype=np.uint64); M32 = np.uint64(0xFFFFFFFF)
xn_np = xn.cpu().numpy().astype(np.float32)
rng = np.random.default_rng(args.seed)

def centred(t):
    t = t.double(); return (t - t.mean(0, keepdim=True)).cpu().numpy()
X = centred(x); MU = centred(mu); LSD = centred(logsd)
HF = hf.double().cpu().numpy()

def pair_corr(A, i, j):
    a = A[i] - A[i].mean(1, keepdims=True); b = A[j] - A[j].mean(1, keepdims=True)
    num = (a * b).sum(1); den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12
    return float(np.mean(num / den))

def far(i, j):
    return np.linalg.norm(xn_np[i] - xn_np[j], axis=1) > args.min_dist

def random_pairs(n):
    i = rng.integers(0, N, 3 * n); j = rng.integers(0, N, 3 * n)
    k = far(i, j) & (i != j); return i[k][:n], j[k][:n]

ri, rj = random_pairs(args.n_pairs)
rows = []
for L in range(nL):
    res = int(res_list[L]); hs = int(offs[L + 1] - offs[L])
    pos = xn_np * np.float32(res - 2) + np.float32(0.5)
    v = np.floor(pos + np.float32(0.5)).astype(np.int64)        # dominant (nearest) corner
    hashed = res ** 3 > hs
    if hashed:
        u = v.astype(np.uint64)
        h = ((u[:, 0] * PR[0]) & M32) ^ ((u[:, 1] * PR[1]) & M32) ^ ((u[:, 2] * PR[2]) & M32)
        slot = (h % np.uint64(hs)).astype(np.int64)
    else:
        slot = (v[:, 0] + v[:, 1] * res + v[:, 2] * res * res) % hs
    vkey = (v[:, 0] * res + v[:, 1]) * res + v[:, 2]
    order = np.argsort(slot, kind="stable"); s_sorted = slot[order]
    bounds = np.flatnonzero(np.diff(s_sorted)) + 1
    groups = [grp for grp in np.split(order, bounds) if len(grp) > 1]
    ci, cj = [], []
    if groups:
        sizes = np.array([len(gp) for gp in groups], dtype=np.float64)
        pick = rng.choice(len(groups), size=8 * args.n_pairs, p=sizes / sizes.sum())
        for gi in pick:
            gp = groups[gi]; a, b = rng.choice(gp, 2, replace=False)
            if vkey[a] != vkey[b]:
                ci.append(a); cj.append(b)
        ci, cj = np.array(ci, dtype=np.int64), np.array(cj, dtype=np.int64)
        k = far(ci, cj); ci, cj = ci[k][:args.n_pairs], cj[k][:args.n_pairs]
    sl = slice(L * F, (L + 1) * F)
    row = dict(level=L, res=res, hashed=bool(hashed), n_colliding_pairs=int(len(ci)))
    if len(ci) >= 200:
        for name, A in (("hash_level", HF[:, sl]), ("feat", X), ("pred_mean", MU), ("pred_logsd", LSD)):
            c = pair_corr(A, ci, cj); r = pair_corr(A, ri, rj)
            row[name] = dict(colliding=c, random=r, excess=c - r)
    rows.append(row)
    if "feat" in row:
        print(f"L{L:2d} res={res:4d} hashed={int(hashed)} pairs={len(ci):6d}  "
              + "  ".join(f"{n}: {row[n]['colliding']:+.3f}/{row[n]['random']:+.3f} (ex {row[n]['excess']:+.3f})"
                          for n in ("hash_level", "feat", "pred_mean", "pred_logsd")), flush=True)
    else:
        print(f"L{L:2d} res={res:4d} hashed={int(hashed)} pairs={len(ci)} (too few)", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(repo=args.repo, code_dir=REPO, model_path=MODEL_PATH, n_anchors=int(N),
               min_dist=args.min_dist, n_pairs=args.n_pairs, levels=rows), open(OUT, "w"), indent=1)
print("saved", OUT)
