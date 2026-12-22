"""
Sharpness of the feat prediction (HAC++ vs CARL-GS).

For every coded feat element, records (in units of the quantization step Q)
  sd   : sd of the predicted 2-component Gaussian mixture
  err  : |x - mu|, the actual error of the predicted mixture mean
and stores log2 histograms of both, their medians / means, the median of |x-mu|/sd (~0.67 when
calibrated) and the bits per element. A calibrated model that is sharper has both
distributions shifted to smaller values.

Usage (HAC_env_pytorch2):
  python measure_sharpness.py --repo {carl,official} --model_path M --out_json J
      [--repo_dir DIR] [--context_off] [--reno_ckpt P]
"""
import argparse, json, math, os, re, sys
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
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
x = rec["x"].double()
Q = rec["Q"].double().expand_as(x) if torch.is_tensor(rec["Q"]) else torch.full_like(x, float(rec["Q"]))
ps = [t.double() for t in rec["probs"]]; ms = [t.double() for t in rec["means"]]
ss = [torch.clamp(t.double(), min=1e-9) for t in rec["scales"]]
mu = sum(a * b for a, b in zip(ps, ms))
var = sum(a * (s_ ** 2 + m_ ** 2) for a, m_, s_ in zip(ps, ms, ss)) - mu ** 2
sd = torch.sqrt(torch.clamp(var, min=1e-18)) / Q
err = (x - mu).abs() / Q
SQ2 = math.sqrt(2.0)
lo = sum(a * 0.5 * (1 + torch.erf((x - 0.5 * Q - m_) / (s_ * SQ2))) for a, m_, s_ in zip(ps, ms, ss))
hi = sum(a * 0.5 * (1 + torch.erf((x + 0.5 * Q - m_) / (s_ * SQ2))) for a, m_, s_ in zip(ps, ms, ss))
bits = -torch.log2(torch.clamp((hi - lo).abs(), min=1e-6))
edges = np.linspace(-8, 6, 141)
def h(t):
    v = torch.log2(torch.clamp(t, min=2.0 ** -8 + 1e-9, max=2.0 ** 6 - 1e-9)).reshape(-1).float().cpu().numpy()
    c, _ = np.histogram(v, bins=edges); return (c / c.sum()).tolist()
out = dict(repo=args.repo, code_dir=REPO, model_path=MODEL_PATH, n_elements=int(x.numel()),
           log2_edges=edges.tolist(), hist_log2_sd=h(sd), hist_log2_err=h(err),
           median_sd=float(sd.median()), median_err=float(err.median()),
           mean_log2_sd=float(torch.log2(sd).mean()), median_err_over_sd=float((err / sd).median()),
           bits_per_element=float(bits.mean()))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"))
print(f"median sd={out['median_sd']:.3f} median |err|={out['median_err']:.3f} "
      f"median(|err|/sd)={out['median_err_over_sd']:.3f} bits/el={out['bits_per_element']:.3f}")
