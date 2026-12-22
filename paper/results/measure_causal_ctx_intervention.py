"""
Does CARL-GS use its causal neighbour context meaningfully? (inference-time intervention)

Loads a trained CARL-GS checkpoint and runs estimate_final_bits() (MLPs in FP32, same as
the calibration analysis) under four conditions, changing ONLY the causal neighbour
context that causal_knn aggregates:
  true      : unchanged (the neighbours the model was trained with)
  shuffled  : each anchor receives the aggregated neighbour context of a random other
              anchor (rows of causal_ctx permuted; same distribution, wrong neighbours)
  zero_ctx  : aggregated neighbour context set to zero (distance statistics kept)
  no_corr   : the causal_knn correction is bypassed (context = raw hash feature)
Reports feat / scaling / offsets / total coded MB for each condition.

Usage (HAC_env_pytorch2):
  python measure_causal_ctx_intervention.py --model_path M --out_json J [--repo_dir DIR]
"""
import argparse, json, math, os, re, sys
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--iteration", type=int, default=30000)
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--reno_ckpt", default=None, help="RENO pretrained ckpt (default: <repo>/submodules/reno/model/Ford/ckpt.pt)")
p.add_argument("--repo_dir", default=None)
args = p.parse_args()

REPO = args.repo_dir or "/workspace/HAC-plus"
args.repo = "carl"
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
xyz_npz_path = os.path.join(bs, "xyz_gpcc.npz")
if os.path.exists(xyz_npz_path):
    import numpy as np
    g.voxel_size = float(np.load(xyz_npz_path, allow_pickle=True)["voxel_size"])
if args.repo == "carl":
    g._exclude_anchor_cond_norm_size = True


ck = g.causal_knn
orig_agg = ck.aggregate_only
orig_fuse = ck.apply_fusion
MODE = {"m": "true"}
gen = torch.Generator(device="cuda").manual_seed(args.seed)

def agg(hash_feats, anchor_pos, chunk_size=3000):
    ctx = orig_agg(hash_feats, anchor_pos, chunk_size=chunk_size)
    m = MODE["m"]
    if m == "shuffled":
        perm = torch.randperm(ctx.shape[0], generator=gen, device=ctx.device)
        ctx = ctx[perm]
    elif m == "zero_ctx":
        ctx = ctx.clone()
        D = hash_feats.shape[-1]
        ctx[..., :D] = 0
    return ctx
def fuse(hash_feats, causal_ctx):
    if MODE["m"] == "no_corr":
        return hash_feats
    return orig_fuse(hash_feats, causal_ctx)
ck.aggregate_only = agg
ck.apply_fusion = fuse

def parse(log):
    out = {}
    for k in ("anchor", "feat", "scaling", "offsets", "hash", "masks", "MLPs", "Total"):
        m = re.search(rf"{k} ([0-9.]+)", log)
        out[k] = float(m.group(1)) if m else None
    out["attrs"] = out["feat"] + out["scaling"] + out["offsets"]
    return out

CAP = {}
def wrap_mix(mod, key):
    orig = mod.forward
    def f(x, *rest, Q=None, **kw):
        k = len(rest) // 3
        CAP.setdefault(MODE["m"], {})[key] = dict(x=x.detach().cpu(), means=[t.detach().cpu() for t in rest[:k]],
            scales=[t.detach().cpu() for t in rest[k:2*k]], probs=[t.detach().cpu() for t in rest[2*k:3*k]],
            Q=Q.detach().cpu() if torch.is_tensor(Q) else Q)
        return orig(x, *rest, Q=Q, **kw)
    mod.forward = f
def wrap_gauss(mod):
    orig = mod.forward
    def f(x, mean, scale, Q=None, *a, **kw):
        d = CAP.setdefault(MODE["m"], {})
        key = "scaling" if "scaling" not in d or d.get("_done_off") else "offsets"
        d[key] = dict(x=x.detach().cpu(), means=[mean.detach().cpu()], scales=[scale.detach().cpu()], probs=None,
                      Q=Q.detach().cpu() if torch.is_tensor(Q) else Q)
        if key == "offsets": d["_done_off"] = True
        return orig(x, mean, scale, Q, *a, **kw)
    mod.forward = f
wrap_mix(g.EG_mix_prob_2, "feat")
wrap_gauss(g.entropy_gaussian)

SQ2 = math.sqrt(2.0)
def bits_of(x, Q, rec, sel=None, chunk=2_000_000):
    if not torch.is_tensor(Q): Q = torch.full_like(x, float(Q))
    Q = Q.expand_as(x) if Q.shape != x.shape else Q
    xm = x.mean(); x = torch.clamp(x, min=(xm - 15000 * Q), max=(xm + 15000 * Q))
    means = rec["means"]; scales = [torch.clamp(t, min=1e-9) for t in rec["scales"]]
    probs = rec["probs"] if rec["probs"] is not None else [torch.ones_like(x)]
    flat = [t.expand(x.shape).reshape(-1) for t in [x, Q] + means + scales + probs]
    if sel is not None:
        sm = sel.reshape(-1); flat = [t[sm] for t in flat]
    k = len(means); tot = 0.0
    for i in range(0, flat[0].numel(), chunk):
        c = [t[i:i+chunk].cuda().double() for t in flat]
        xx, QQ = c[0], c[1]; mm, ss, pp = c[2:2+k], c[2+k:2+2*k], c[2+2*k:2+3*k]
        lo = sum(p_ * 0.5 * (1 + torch.erf((xx - 0.5*QQ - m_) / (s_ * SQ2))) for m_, s_, p_ in zip(mm, ss, pp))
        hi = sum(p_ * 0.5 * (1 + torch.erf((xx + 0.5*QQ - m_) / (s_ * SQ2))) for m_, s_, p_ in zip(mm, ss, pp))
        b = -torch.log2(torch.clamp((hi - lo).abs(), min=1e-6))
        tot += float(torch.nan_to_num(b, nan=0.0, posinf=0.0).sum())
    return tot / 8 / 1024 / 1024

res = dict(model_path=MODEL_PATH, code_dir=REPO, conditions={})
for m in ("true", "shuffled", "zero_ctx", "no_corr"):
    MODE["m"] = m
    with torch.no_grad():
        log = g.estimate_final_bits()
    torch.cuda.empty_cache()
    r = parse(log)
    res["conditions"][m] = r
    print(f"{m:9s} feat={r['feat']:.4f} scaling={r['scaling']:.4f} offsets={r['offsets']:.4f} attrs={r['attrs']:.4f} MB", flush=True)
with torch.no_grad():
    mask_anchor = g.get_mask_anchor.to(torch.bool)[:, 0]
    _mask = g.get_mask[mask_anchor]
    offsel = _mask.repeat(1, 1, 3).view(-1, 3 * g.n_offsets).bool().cpu()
    torch.cuda.empty_cache()
T = CAP["true"]
for m in ("true", "shuffled", "zero_ctx", "no_corr"):
    C = CAP[m]
    fx = {a: bits_of(T[a]["x"], T[a]["Q"], C[a], sel=(offsel if a == "offsets" else None)) for a in ("feat", "scaling", "offsets")}
    fx["attrs"] = sum(fx.values())
    res["conditions"][m]["fixed_symbols_MB"] = fx
tf = res["conditions"]["true"]["fixed_symbols_MB"]
for m in ("shuffled", "zero_ctx", "no_corr"):
    fx = res["conditions"][m]["fixed_symbols_MB"]
    fx["feat_vs_true_pct"] = 100 * (fx["feat"] / tf["feat"] - 1)
    fx["attrs_vs_true_pct"] = 100 * (fx["attrs"] / tf["attrs"] - 1)
    print(f"[fixed symbols] {m:9s} feat {fx['feat_vs_true_pct']:+.2f}%  attrs {fx['attrs_vs_true_pct']:+.2f}%")
t = res["conditions"]["true"]["attrs"]
for m in ("shuffled", "zero_ctx", "no_corr"):
    res["conditions"][m]["attrs_vs_true_pct"] = 100 * (res["conditions"][m]["attrs"] / t - 1)
    print(f"{m:9s} attrs vs true: {res['conditions'][m]['attrs_vs_true_pct']:+.2f}%")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
