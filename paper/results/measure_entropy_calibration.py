"""
Measure how well the entropy model's predicted distribution matches the actual
(quantized) attribute values, for CARL-GS (this repo) and the official HAC++
(/workspace/HAC-plus-origin), on the same trained checkpoints that
estimate_final_bits() reports sizes for.

Method: wrap the model's own entropy modules (EG_mix_prob_2/3 for feat,
entropy_gaussian for scaling then offsets) and record their inputs during
estimate_final_bits(). Both implementations use the identical likelihood
formula (Gaussian / 2-component Gaussian mixture integrated over [x-Q/2, x+Q/2]),
so the recorded (x, mixture params, Q) fully define the coding distribution.

Metrics per attribute (feat / scaling / offsets; offsets restricted to
unmasked slots, exactly as estimate_final_bits counts them):
  (a) bits per element  = mean -log2(max(P(bin), 1e-6))   (the coded cost)
  (b) normalized residual z = Phi^{-1}(u) with u the randomized PIT below.
      For a single Gaussian with Q -> 0 this is (x - mu)/sigma. If the model
      is calibrated, z ~ N(0,1). Reported: mean, std, KL(hist || N(0,1)).
  (c) randomized PIT u = F(x-Q/2) + v*(F(x+Q/2)-F(x-Q/2)), v ~ U(0,1).
      Calibrated -> u ~ U(0,1). Reported: KL(hist || uniform), max |dev|.
Histograms are stored for plotting.

Usage:
  python measure_entropy_calibration.py --repo {carl,official} --model_path M
      --out_json J [--causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 ...]
Run with the HAC_env_pytorch2 interpreter. MLPs are evaluated in FP32 for both
methods (no PTQ) so that the comparison isolates the context/entropy model.
"""
import argparse, json, math, os, sys, re
from argparse import Namespace

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--iteration", type=int, default=30000)
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--n_bins_pit", type=int, default=20)
p.add_argument("--n_bins_z", type=int, default=80)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--repo_dir", default=None, help="override code dir (e.g. an older CARL-GS snapshot for pre-2026-11-30 checkpoints)")
args = p.parse_args()

REPO = args.repo_dir or ("/workspace/HAC-plus" if args.repo == "carl" else "/workspace/HAC-plus-origin")
MODEL_PATH = os.path.abspath(args.model_path)
OUT_JSON = os.path.abspath(args.out_json)
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch
from scene.gaussian_model import GaussianModel

model_path = MODEL_PATH
cfg = eval(open(os.path.join(model_path, "cfg_args")).read())
# log2 / log2_2D / n_features from the training log Namespace when present
log2, log2_2D, n_features = 13, 15, 4
for fn in ("outputs.log", "training.log"):
    fp = os.path.join(model_path, fn)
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
              log2_hashmap_size_2D=log2_2D, decoded_version=True,
              is_synthetic_nerf=is_synth)
if args.repo == "carl":
    common.update(dict(plane_fusion='concat', use_level_gate=True, use_gated_mlp=False,
                       use_spatial_context=False, use_joint_context=False,
                       use_anchor_cond_norm=True, use_causal_knn=True,
                       causal_knn_K=args.causal_knn_K,
                       causal_knn_hidden_mult=args.causal_knn_hidden_mult,
                       mlp_grid_hidden_mult=args.mlp_grid_hidden_mult,
                       use_3gmm=False, use_reno=True,
                       reno_ckpt_path="/workspace/HAC-plus/submodules/reno/model/Ford/ckpt.pt"))
g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                  cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank,
                  **common)
pc_dir = os.path.join(model_path, "point_cloud", f"iteration_{args.iteration}")
g.load_ply_sparse_gaussian(os.path.join(pc_dir, "point_cloud.ply"))
g.load_mlp_checkpoints(os.path.join(pc_dir, "checkpoint.pth"))
g.eval()
bs = os.path.join(model_path, "bitstreams")
g.x_bound_min = torch.load(os.path.join(bs, "x_bound_min.pkl")).cuda()
g.x_bound_max = torch.load(os.path.join(bs, "x_bound_max.pkl")).cuda()
xyz_npz_path = os.path.join(bs, "xyz_gpcc.npz")
if os.path.exists(xyz_npz_path):
    import numpy as np
    g.voxel_size = float(np.load(xyz_npz_path, allow_pickle=True)["voxel_size"])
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
    log_info = g.estimate_final_bits()
    mask_anchor = g.get_mask_anchor.to(torch.bool)[:, 0]
    _mask = g.get_mask[mask_anchor]
    mask_tmp = _mask.repeat(1, 1, 3).view(-1, 3 * g.n_offsets).bool()

assert len(captured["mix"]) == 1 and len(captured["gauss"]) == 2, \
    (len(captured["mix"]), len(captured["gauss"]))

SQ2 = math.sqrt(2.0)
def ncdf(x, m, s):
    return 0.5 * (1 + torch.erf((x - m) / (s * SQ2)))

gen = torch.Generator(device="cuda").manual_seed(args.seed)

def analyse(rec, sel=None, chunk=4_000_000):
    x = rec["x"]
    Q = rec["Q"]
    if not torch.is_tensor(Q):
        Q = torch.full_like(x, float(Q))
    Q = Q.expand_as(x) if Q.shape != x.shape else Q
    # same clamp as the entropy modules (use_clamp=True in both repos)
    xm = x.mean()
    x = torch.clamp(x, min=(xm - 15000 * Q), max=(xm + 15000 * Q))
    means, scales = rec["means"], [torch.clamp(s, min=1e-9) for s in rec["scales"]]
    probs = rec["probs"] if rec["probs"] is not None else [torch.ones_like(x)]
    tensors = [x, Q] + means + scales + probs
    flat = [t.reshape(-1) for t in tensors]
    if sel is not None:
        s = sel.reshape(-1)
        flat = [t[s] for t in flat]
    n = flat[0].numel()
    k = len(means)
    bits_sum = 0.0
    zsum = z2sum = 0.0
    nb_u, nb_z = args.n_bins_pit, args.n_bins_z
    hist_u = torch.zeros(nb_u, device="cuda", dtype=torch.float64)
    hist_z = torch.zeros(nb_z, device="cuda", dtype=torch.float64)
    nonfinite = 0
    for i in range(0, n, chunk):
        c = [t[i:i + chunk].double() for t in flat]
        xx, QQ = c[0], c[1]
        mm, ss, pp = c[2:2 + k], c[2 + k:2 + 2 * k], c[2 + 2 * k:2 + 3 * k]
        lo = sum(p_ * ncdf(xx - 0.5 * QQ, m_, s_) for m_, s_, p_ in zip(mm, ss, pp))
        hi = sum(p_ * ncdf(xx + 0.5 * QQ, m_, s_) for m_, s_, p_ in zip(mm, ss, pp))
        lik = torch.clamp((hi - lo).abs(), min=1e-6)
        b = -torch.log2(lik)
        ok = torch.isfinite(b) & torch.isfinite(lo) & torch.isfinite(hi)
        nonfinite += int((~ok).sum())
        bits_sum += float(b[ok].sum())
        v = torch.rand(xx.shape, generator=gen, device="cuda", dtype=torch.float64)
        u = (lo + v * (hi - lo))[ok].clamp(1e-12, 1 - 1e-12)
        z = math.sqrt(2.0) * torch.erfinv(2 * u - 1)
        zsum += float(z.sum()); z2sum += float((z * z).sum())
        hist_u += torch.histc(u, bins=nb_u, min=0.0, max=1.0).double()
        hist_z += torch.histc(z.clamp(-4.999, 4.999), bins=nb_z, min=-5.0, max=5.0).double()
    m_ok = n - nonfinite
    pu = (hist_u / hist_u.sum()).cpu()
    pz = (hist_z / hist_z.sum()).cpu()
    edges = torch.linspace(-5, 5, nb_z + 1, dtype=torch.float64)
    ref = 0.5 * (torch.erf(edges[1:] / SQ2) - torch.erf(edges[:-1] / SQ2))
    ref[0] += 0.5 * (1 + math.erf(-5 / SQ2)); ref[-1] += 0.5 * (1 - math.erf(5 / SQ2))
    eps = 1e-12
    kl_u = float((pu * torch.log((pu + eps) / (1.0 / nb_u))).sum())
    kl_z = float((pz * torch.log((pz + eps) / (ref + eps))).sum())
    zmean = zsum / m_ok
    zstd = math.sqrt(max(z2sum / m_ok - zmean ** 2, 0.0))
    return dict(n_elements=n, n_nonfinite=nonfinite,
                bits_per_element=bits_sum / m_ok, total_MB=bits_sum / 8 / 1024 / 1024,
                z_mean=zmean, z_std=zstd, kl_z_vs_normal_nats=kl_z,
                kl_pit_vs_uniform_nats=kl_u,
                pit_max_abs_dev=float((pu - 1.0 / nb_u).abs().max() * nb_u),
                hist_pit=pu.tolist(), hist_z=pz.tolist())

res = {
    "repo": args.repo, "code_dir": REPO, "model_path": model_path, "source_path": cfg.source_path,
    "n_anchors_coded": int(mask_anchor.sum()),
    "estimate_final_bits_log": log_info,
    "mlp_precision": "fp32 (no PTQ)",
    "feat": analyse(captured["mix"][0]),
    "scaling": analyse(captured["gauss"][0]),
    "offsets": analyse(captured["gauss"][1], sel=mask_tmp),
}
tot_bits = sum(res[a]["bits_per_element"] * (res[a]["n_elements"] - res[a]["n_nonfinite"]) for a in ("feat", "scaling", "offsets"))
tot_n = sum(res[a]["n_elements"] - res[a]["n_nonfinite"] for a in ("feat", "scaling", "offsets"))
res["all_attrs"] = dict(bits_per_element=tot_bits / tot_n, total_MB=tot_bits / 8 / 1024 / 1024,
                        bits_per_anchor=tot_bits / res["n_anchors_coded"])
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
json.dump(res, open(OUT_JSON, "w"), indent=1)
for a in ("feat", "scaling", "offsets"):
    r = res[a]
    print(f"{a:8s} n={r['n_elements']:>10d} bits/el={r['bits_per_element']:.4f} MB={r['total_MB']:.4f} "
          f"z={r['z_mean']:+.3f}/{r['z_std']:.3f} KLz={r['kl_z_vs_normal_nats']:.4f} KLpit={r['kl_pit_vs_uniform_nats']:.4f}")
print("ALL", res["all_attrs"])
