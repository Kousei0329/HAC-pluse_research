"""Measure encoding time, decoding time and rendering FPS of a trained checkpoint
under controlled conditions (for the enc/dec-time table).

Works for both CARL-GS (this repo) and the official HAC++ (HAC-plus-origin).
The checkpoint is loaded exactly as for evaluation (decoded_version=True,
x_bound from bitstreams/). CARL-GS entropy MLPs are INT8-quantized (the
configuration reported in the paper) and the fine-tuned RENO (reno_adapted.pt)
is used for the anchor positions. Bitstreams are written to a temporary
directory; the checkpoint directory is not modified.

Per repeat: conduct_encoding -> conduct_decoding -> render all test views.
FPS follows train.py/render_set: 1 / mean(prefilter+render time) over the test
views, skipping the first 5. The first repeat is a warm-up and is reported but
excluded from the median.

GPU state (name, utilization, other compute processes) is recorded before and
after; the run is marked "gpu_shared": true if another process used the GPU.

Usage (HAC_env_pytorch2):
  python measure_codec_timing.py --repo carl --model_path M --out_json J \
      [--causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4] [--repeats 4]
  python measure_codec_timing.py --repo official --model_path M --out_json J
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, statistics

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["carl", "official"], required=True)
p.add_argument("--repo_dir", default=None)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--repeats", type=int, default=4, help="including 1 warm-up")
p.add_argument("--causal_knn_K", type=int, default=8)
p.add_argument("--causal_knn_hidden_mult", type=int, default=2)
p.add_argument("--mlp_grid_hidden_mult", type=int, default=4)
p.add_argument("--no_level_gate", action="store_true")
p.add_argument("--variant", default="int8", help="CARL-GS MLP quantization (int8 / fp32)")
args = p.parse_args()

REPO = args.repo_dir or ("/workspace/HAC-plus" if args.repo == "carl" else "/workspace/HAC-plus-origin")
MP = os.path.abspath(args.model_path)
OUT = os.path.abspath(args.out_json)
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch
from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import prefilter_voxel, render
from utils.image_utils import psnr
from argparse import Namespace


def gpu_state():
    q = lambda a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
    name, util, mem = [x.strip() for x in q(["--query-gpu=name,utilization.gpu,memory.used"]).split("\n")[0].split(",")]
    procs = [l for l in q(["--query-compute-apps=pid,used_memory"]).split("\n") if l.strip()]
    others = [l for l in procs if l.split(",")[0].strip() != str(os.getpid())]
    return dict(name=name, util_pct=int(util), mem_used_MiB=int(mem), other_compute_procs=others)


cfg = eval(open(os.path.join(MP, "cfg_args")).read())
cfg.model_path = MP
txt = open(os.path.join(MP, "outputs.log"), errors="ignore").read()
hp = {}
for k, d in (("log2", 13), ("log2_2D", 15), ("n_features", 4)):
    m = re.search(r"[ (,]" + k + r"=(\d+)", txt)
    hp[k] = int(m.group(1)) if m else d
is_synth = os.path.exists(os.path.join(cfg.source_path, "transforms_train.json"))
kw = dict(n_features_per_level=hp["n_features"], log2_hashmap_size=hp["log2"],
          log2_hashmap_size_2D=hp["log2_2D"], decoded_version=True, is_synthetic_nerf=is_synth)
if args.repo == "carl":
    reno = os.path.join(MP, "reno_adapted.pt")
    assert os.path.exists(reno), f"{reno} missing (paper sizes use the fine-tuned RENO)"
    kw.update(plane_fusion="concat", use_level_gate=not args.no_level_gate, use_gated_mlp=False,
              use_spatial_context=False, use_joint_context=False, use_anchor_cond_norm=True,
              use_causal_knn=True, causal_knn_K=args.causal_knn_K,
              causal_knn_hidden_mult=args.causal_knn_hidden_mult,
              mlp_grid_hidden_mult=args.mlp_grid_hidden_mult, use_3gmm=False,
              use_reno=True, reno_ckpt_path=reno)

before = gpu_state()
with torch.no_grad():
    g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                      cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank, **kw)
    scene = Scene(cfg, g, load_iteration=-1, shuffle=False)
    g.eval()
    bs = os.path.join(MP, "bitstreams")
    g.x_bound_min = torch.load(os.path.join(bs, "x_bound_min.pkl")).cuda()
    g.x_bound_max = torch.load(os.path.join(bs, "x_bound_max.pkl")).cuda()
    # BungeeNeRF/Mip-NeRF360 pass --voxel_size 0.0 at train time (CLI sentinel resolved inside
    # create_from_pcd, which only runs on from-scratch training); loading via load_iteration here
    # never recomputes it, so cfg.voxel_size stays 0.0 and conduct_encoding's anchor/voxel_size
    # division produces NaN. Recover the real value from the already-encoded xyz_gpcc.npz instead.
    xyz_npz = os.path.join(bs, "xyz_gpcc.npz")
    if os.path.exists(xyz_npz):
        import numpy as np
        g.voxel_size = float(np.load(xyz_npz, allow_pickle=True)["voxel_size"])
    if args.repo == "carl":
        g._exclude_anchor_cond_norm_size = True
        if args.variant.startswith("int"):
            g.quantize_mlps_(bits=int(args.variant[3:]))
    bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    cams = scene.getTestCameras()

    runs = []
    for r in range(args.repeats):
        with tempfile.TemporaryDirectory() as tmp:
            torch.cuda.synchronize(); t0 = time.time()
            enc_log = g.conduct_encoding(pre_path_name=tmp)
            torch.cuda.synchronize(); t1 = time.time()
            dec_log = g.conduct_decoding(pre_path_name=tmp)
            torch.cuda.synchronize(); t2 = time.time()
            bytes_on_disk = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp))
        ts, ps = [], []
        for v in cams:
            torch.cuda.synchronize(); a = time.time()
            m = prefilter_voxel(v, g, pipe, bg)
            img = render(v, g, pipe, bg, visible_mask=m)["render"]
            torch.cuda.synchronize(); ts.append(time.time() - a)
            ps.append(psnr(torch.clamp(img, 0, 1), torch.clamp(v.original_image.cuda(), 0, 1)).mean().item())
        enc_tot = re.findall(r"Encoded time in s:.*?Total ([0-9.]+)", str(enc_log))
        dec_tot = re.findall(r"Decoded time in s:.*?Total ([0-9.]+)", str(dec_log))
        size = re.findall(r"Encoded sizes in MB:.*?Total ([0-9.]+)", str(enc_log))
        runs.append(dict(enc_wall_s=t1 - t0, dec_wall_s=t2 - t1,
                         enc_log_s=float(enc_tot[-1]) if enc_tot else None,
                         dec_log_s=float(dec_tot[-1]) if dec_tot else None,
                         fps=1.0 / (sum(ts[5:]) / len(ts[5:])), psnr=sum(ps) / len(ps),
                         enc_log_total_MB=float(size[-1]) if size else None,
                         bitstream_bytes=bytes_on_disk))
        print(json.dumps(runs[-1]), flush=True)
after = gpu_state()

meas = runs[1:] if len(runs) > 1 else runs
med = {k: statistics.median([x[k] for x in meas if x[k] is not None])
       for k in ("enc_wall_s", "dec_wall_s", "enc_log_s", "dec_log_s", "fps", "psnr", "enc_log_total_MB")
       if any(x[k] is not None for x in meas)}
res = dict(repo=args.repo, model_path=MP, variant=args.variant if args.repo == "carl" else "fp32",
           n_test_views=len(cams), median=med, runs=runs, gpu_before=before, gpu_after=after,
           # nvidia-smi may report this process under a host PID (containers), so one
           # extra process after the run is this job itself; only more than one counts.
           gpu_shared=bool(before["other_compute_procs"] or len(after["other_compute_procs"]) > 1
                           or before["util_pct"] > 5))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res["median"], indent=1), "gpu_shared:", res["gpu_shared"])
