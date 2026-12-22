"""
Has the entropy model absorbed the LOCAL information shared by neighbouring anchors?
(HAC++ vs CARL-GS, same metric on each model's own anchors)

Feat values of spatially neighbouring anchors are correlated (local structure). If an
entropy model has absorbed that local information into its prediction, the prediction
residuals r = (x - mu) / sd (mixture mean / sd, per element) of neighbouring anchors are
much less correlated than the raw values. For each coded anchor we take its k nearest
coded anchors (normalized coordinates) and compute, per feat dimension, the Pearson
correlation over (anchor, neighbour) pairs of
  raw   : x (centred per dimension)
  resid : r
and the same for random far pairs as a reference. Reported:
  corr_raw, corr_resid (mean over dims), retained = corr_resid / corr_raw,
also by neighbour rank (1st..kth nearest) and by neighbour-distance quintile.
A smaller "retained" means more of the neighbour-shared information has been predicted.

Usage (HAC_env_pytorch2):
  python measure_local_info_residual.py --repo {carl,official} --model_path M --out_json J [--repo_dir DIR]
"""
import argparse, json, math, os, re, sys
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--k", type=int, default=8)
p.add_argument("--context_off", action="store_true", help="CARL-GS checkpoint trained without causal_knn and AnchorCondNorm")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--iteration", type=int, default=30000)
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--reno_ckpt", default=None, help="RENO pretrained ckpt (default: <repo>/submodules/reno/model/Ford/ckpt.pt)")
p.add_argument("--repo_dir", default=None)
args = p.parse_args()

REPO = args.repo_dir or ("/workspace/HAC-plus" if args.repo == "carl" else "/workspace/HAC-plus-origin")
MODEL_PATH = os.path.abspath(args.model_path)
OUT = os.path.abspath(args.out_json)
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
from scipy.spatial import cKDTree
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
                       use_anchor_cond_norm=not args.context_off, use_causal_knn=not args.context_off,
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
xyz_npz_path = os.path.join(bs, "xyz_gpcc.npz")
if os.path.exists(xyz_npz_path):
    import numpy as np
    g.voxel_size = float(np.load(xyz_npz_path, allow_pickle=True)["voxel_size"])
if args.repo == "carl" and not args.context_off:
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


rec = captured["mix"][0]
N = anchor.shape[0]
x = rec["x"].double()
Q = rec["Q"].double().expand_as(x) if torch.is_tensor(rec["Q"]) else torch.full_like(x, float(rec["Q"]))
ps = [t.double() for t in rec["probs"]]; ms = [t.double() for t in rec["means"]]
ss = [torch.clamp(t.double(), min=1e-9) for t in rec["scales"]]
mu = sum(a * b for a, b in zip(ps, ms))
var = sum(a * (s_ ** 2 + m_ ** 2) for a, m_, s_ in zip(ps, ms, ss)) - mu ** 2
sd = torch.sqrt(torch.clamp(var, min=1e-18))
X = (x - x.mean(0, keepdim=True)).cpu().numpy()
R = ((x - mu) / sd).cpu().numpy()
R = R - R.mean(0, keepdims=True)
xn_np = xn.cpu().numpy().astype(np.float64)
tree = cKDTree(xn_np)
dk, ik = tree.query(xn_np, k=args.k + 1)
dk, ik = dk[:, 1:], ik[:, 1:]

def dimcorr(A, i, j):
    a, b = A[i], A[j]
    a = a - a.mean(0); b = b - b.mean(0)
    c = (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)
    return float(np.nanmean(c))

def block(i, j):
    cr, cs = dimcorr(X, i, j), dimcorr(R, i, j)
    return dict(n_pairs=int(len(i)), corr_raw=cr, corr_resid=cs, retained=cs / cr if cr > 1e-6 else None)

rng = np.random.default_rng(args.seed)
ai = np.repeat(np.arange(N), args.k); aj = ik.reshape(-1); ad = dk.reshape(-1)
out = dict(repo=args.repo, code_dir=REPO, model_path=MODEL_PATH, n_anchors=int(N), k=args.k)
out["all_knn"] = block(ai, aj)
out["by_rank"] = [block(np.arange(N), ik[:, r]) for r in range(args.k)]
qs = np.quantile(ad, np.linspace(0, 1, 6)[1:-1]); qb = np.searchsorted(qs, ad)
out["by_distance_quintile"] = [dict(**block(ai[qb == q], aj[qb == q]), mean_dist=float(ad[qb == q].mean())) for q in range(5)]
ri = rng.integers(0, N, 200000); rj = rng.integers(0, N, 200000); kk = ri != rj
out["random_pairs"] = block(ri[kk], rj[kk])
out["mean_feat_bits_note"] = "see measure_entropy_calibration for bits"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
a = out["all_knn"]
print(f"kNN(k={args.k}) corr_raw={a['corr_raw']:+.3f} corr_resid={a['corr_resid']:+.3f} retained={a['retained']:.3f}")
print("by rank retained:", [round(b['retained'], 3) for b in out['by_rank']])
print("by dist quintile (raw/resid):", [(round(b['corr_raw'], 3), round(b['corr_resid'], 3)) for b in out['by_distance_quintile']])
print(f"random corr_raw={out['random_pairs']['corr_raw']:+.3f} corr_resid={out['random_pairs']['corr_resid']:+.3f}")
