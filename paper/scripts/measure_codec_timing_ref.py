"""Measure encoding time, decoding time and rendering FPS of the reference methods
(ContextGS, CAT-3DGS, CompGS) with the same protocol as measure_codec_timing.py
(CARL-GS / HAC++), for the reference rows of the enc/dec-time table.

Protocol (identical to measure_codec_timing.py):
  per repeat: encode (bitstream written to a temporary directory) -> decode (read back)
  -> render all test views. Encoding/decoding time = wall-clock time of the whole call,
  including disk I/O. FPS = 1 / mean per-view time over the test views, skipping the
  first 5, where a view's time covers everything needed to produce the image from the
  decoded model (visibility prefiltering, attribute prediction and rasterization).
  4 repeats, the first is a warm-up; the median of the other 3 is reported.
  The checkpoint directory is never modified.

Method-specific notes:
  ContextGS : conduct_encoding / conduct_decoding of the trained model (as in train.py);
              per view prefilter_voxel + render (as in its render_set).
  CAT-3DGS  : conduct_encoding / conduct_decoding. The weighted anchor mask
              (cam_mask=1) is rebuilt from the training cameras exactly as in train.py
              (encoder-side preparation, timed separately as prep_s). As for ContextGS,
              the saved ply holds the decoded parameters, so the model is built with
              decoded_version=True; x_bound (not saved) is set to the min/max of the
              loaded anchors.
  CompGS    : the uncompressed model of the last iteration (point_cloud.ply + weights.pth)
              is compressed with save_weights(update_entropy_model=True) +
              save_compressed_params (G-PCC for positions), and decoded with load_weights
              + load_compressed_params. Per view: visibility filter + attribute
              prediction (predict_time) + rasterization (render_time).

Usage:
  /opt/conda/envs/HAC_env_pytorch2/bin/python measure_codec_timing_ref.py --repo contextgs --model_path M --out_json J
  /opt/conda/envs/cat3dgs_env/bin/python      measure_codec_timing_ref.py --repo cat3dgs   --model_path M --out_json J
  /opt/conda/envs/compgs_env/bin/python       measure_codec_timing_ref.py --repo compgs    --model_path M --out_json J
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, statistics, shutil

p = argparse.ArgumentParser()
p.add_argument("--repo", choices=["contextgs", "cat3dgs", "compgs"], required=True)
p.add_argument("--model_path", required=True)
p.add_argument("--out_json", required=True)
p.add_argument("--repeats", type=int, default=4, help="including 1 warm-up")
args = p.parse_args()

REPO = {"contextgs": "/workspace/ContextGS", "cat3dgs": "/workspace/CAT-3DGS", "compgs": "/workspace/CompGS"}[args.repo]
MP = os.path.abspath(args.model_path)
OUT = os.path.abspath(args.out_json)
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch


def gpu_state():
    q = lambda a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
    name, util, mem = [x.strip() for x in q(["--query-gpu=name,utilization.gpu,memory.used"]).split("\n")[0].split(",")]
    procs = [l for l in q(["--query-compute-apps=pid,used_memory"]).split("\n") if l.strip()]
    others = [l for l in procs if l.split(",")[0].strip() != str(os.getpid())]
    return dict(name=name, util_pct=int(util), mem_used_MiB=int(mem), other_compute_procs=others)


def dir_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def sync():
    torch.cuda.synchronize()


before = gpu_state()
runs, extra = [], {}

# --------------------------------------------------------------------------------------
if args.repo in ("contextgs", "cat3dgs"):
    from argparse import Namespace
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import prefilter_voxel, render
    from utils.image_utils import psnr

    cfg = eval(open(os.path.join(MP, "cfg_args")).read())
    cfg.model_path = MP
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")

    def build():
      with torch.no_grad():
        if args.repo == "contextgs":
              txt = open(os.path.join(MP, "outputs.log"), errors="ignore").read()
              ns = lambda k, d: type(d)(re.search(r"[ (,]" + k + r"=([0-9.]+)", txt).group(1)) if re.search(r"[ (,]" + k + r"=([0-9.]+)", txt) else d
              g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                                cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank,
                                n_features_per_level=ns("n_features", 4), decoded_version=True,
                                level_num=ns("level_num", 3), hyper_divisor=ns("hyper_divisor", 4),
                                target_ratio=ns("target_ratio", 0.2))
              scene = Scene(cfg, g, load_iteration=-1, shuffle=False)
              g.eval()
              enc = lambda tmp: g.conduct_encoding(pre_path_name=tmp)
              dec = lambda tmp, st: g.conduct_decoding(pre_path_name=tmp)
              rk = {}
        else:
              ck = torch.load(os.path.join(MP, "point_cloud", "iteration_40000", "checkpoint.pth"), map_location="cpu")
              slices = [v.shape[1] for k, v in ck["context_mlp"].items() if k.endswith("0.weight")]
              # slices of the channel-wise context: first-layer inputs are cumulative sums
              chcm = [slices[0]] + [slices[i] - slices[i - 1] for i in range(1, len(slices))]
              chcm.append(50 - sum(chcm))
              extra["chcm_slices_list"] = chcm
              g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                                cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank,
                                n_features_per_level=4, chcm_slices_list=chcm,
                                chcm_for_offsets=ck["context_mlp_offsets"] is not None,
                                chcm_for_scaling=ck["context_mlp_scaling"] is not None,
                                decoded_version=True,  # the saved ply holds the decoded (post-codec) parameters
                                attribute_config=cfg.attribute_config)
              del ck
              scene = Scene(cfg, g, load_iteration=-1, shuffle=False)
              g.eval()
              g.update_anchor_bound()
              # weighted anchor mask (train.py, cam_mask k=1)
              sync(); t0 = time.time()
              vis = torch.zeros(g.get_anchor.shape[0], dtype=torch.float, device="cuda")
              for v in scene.getTrainCameras():
                  vis += prefilter_voxel(v, g, pipe, bg).to(torch.float)
              pw = (vis.view(-1, 1) / torch.mean(vis)).repeat(1, 10).unsqueeze(-1)
              sync(); extra["prep_s"] = time.time() - t0
              state = {}
              def enc(tmp):
                  out = g.conduct_encoding(pre_path_name=tmp, weighted_mask=pw)
                  state["patched"] = out[0]
                  return out[1]
              dec = lambda tmp, st: g.conduct_decoding(pre_path_name=tmp, patched_infos=state["patched"], weighted_mask=pw)
              rk = {"step": 40000}

        return scene, g, enc, dec, rk

    for r in range(args.repeats):
        scene, g, enc, dec, rk = build()   # fresh model each repeat: decoding replaces its parameters
        cams = scene.getTestCameras()
        with torch.no_grad():
            ts, ps = [], []
            for v in cams:
                sync(); a = time.time()
                m = prefilter_voxel(v, g, pipe, bg, **rk)
                img = render(v, g, pipe, bg, visible_mask=m)["render"]
                sync(); ts.append(time.time() - a)
                ps.append(psnr(torch.clamp(img, 0, 1), torch.clamp(v.original_image.cuda(), 0, 1)).mean().item())
            with tempfile.TemporaryDirectory() as tmp:
                sync(); t0 = time.time()
                enc_log = enc(tmp)
                sync(); t1 = time.time()
                nbytes = dir_bytes(tmp)
                dec_log = dec(tmp, None)
                sync(); t2 = time.time()
            # PSNR after the encode/decode round trip (reported for transparency)
            ps2 = [psnr(torch.clamp(render(v, g, pipe, bg, visible_mask=prefilter_voxel(v, g, pipe, bg, **rk))["render"], 0, 1),
                        torch.clamp(v.original_image.cuda(), 0, 1)).mean().item() for v in cams]
        size = re.findall(r"Encoded sizes in MB:.*?Total ([0-9.]+)", str(enc_log))
        runs.append(dict(enc_wall_s=t1 - t0, dec_wall_s=t2 - t1, fps=1.0 / (sum(ts[5:]) / len(ts[5:])),
                         psnr=sum(ps) / len(ps), psnr_after_roundtrip=sum(ps2) / len(ps2),
                         enc_log_total_MB=float(size[-1]) if size else None, bitstream_MB=nbytes / 1048576))
        print(json.dumps(runs[-1]), flush=True)
        del g, scene
        torch.cuda.empty_cache()

# --------------------------------------------------------------------------------------
else:
    import yaml
    from Modules.Common import BaseDataset, CustomLogger, RenderSettings
    from Modules.GaussianModels import GaussianModel
    from pytorch_msssim import ssim  # noqa: F401  (import check only)

    log = open(os.path.join(MP, "Log", "Log.txt"), errors="ignore").read()
    y = lambda k: re.search(r"\n\s*" + k + r":\s*(\S+)", log).group(1)
    root, gpcc = y("root"), y("gpcc_codec_path")
    logger = CustomLogger(experiment_dir="Dummy", enable_detail_log=False)
    dataset = BaseDataset(root=root, image_folder="images", logger=logger, device="cuda")
    dataset.eval()
    mk = lambda: GaussianModel(logger=logger, device="cuda", voxel_size=float(y("voxel_size")),
                               derive_factor=int(y("derive_factor")), ref_feats_dim=int(y("ref_feats_dim")),
                               ref_hyper_dim=int(y("ref_hyper_dim")), res_feats_dim=int(y("res_feats_dim")),
                               res_hyper_dim=int(y("res_hyper_dim"))).to("cuda")
    it = sorted(os.listdir(os.path.join(MP, "point_cloud")), key=lambda s: int(s.split("_")[-1]) if s.startswith("iteration_") else -1)[-1]
    def load_src():
        m = mk()
        m.load_uncompressed_params(ply_path=os.path.join(MP, "point_cloud", it, "point_cloud.ply"))
        m.load_weights(weight_path=os.path.join(MP, "point_cloud", it, "weights.pth"))
        m.eval()
        return m
    extra["source_iteration"] = it

    def view_settings(s):
        return RenderSettings(image_height=s.image_height, image_width=s.image_width,
                              tanfovx=s.tan_half_fov_x, tanfovy=s.tan_half_fov_y, campos=s.camera_center,
                              cam_idx=s.cam_idx, viewmatrix=s.world_to_view_proj_mat,
                              projmatrix=s.world_to_image_proj_mat)

    import math
    for r in range(args.repeats):
        src = load_src()   # fresh model each repeat: the entropy-model tables are built during encoding
        tmp = tempfile.mkdtemp()
        try:
            with torch.no_grad():
                sync(); t0 = time.time()
                src.save_weights(os.path.join(tmp, "weights.pth"), update_entropy_model=True)
                src.save_compressed_params(npz_path=os.path.join(tmp, "bitstreams.npz"), gpcc_codec_path=gpcc)
                sync(); t1 = time.time()
                nbytes = dir_bytes(tmp)
                dst = mk()
                sync(); t1b = time.time()
                dst.load_weights(weight_path=os.path.join(tmp, "weights.pth"))
                dst.load_compressed_params(npz_path=os.path.join(tmp, "bitstreams.npz"), gpcc_codec_path=gpcc)
                sync(); t2 = time.time()
                dst.eval()
                ts, ps = [], []
                for i in range(len(dataset)):
                    s = dataset[i]
                    sync(); a = time.time()
                    img, pt, rt = dst.render_inference(render_settings=view_settings(s))
                    sync(); ts.append(time.time() - a)
                    mse = torch.mean((img.clamp(0, 1) - s.img.clamp(0, 1)) ** 2).item()
                    ps.append(-10 * math.log10(mse))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        runs.append(dict(enc_wall_s=t1 - t0, dec_wall_s=t2 - t1b, fps=1.0 / (sum(ts[5:]) / len(ts[5:])),
                         psnr=sum(ps) / len(ps), bitstream_MB=nbytes / 1048576))
        print(json.dumps(runs[-1]), flush=True)
        del dst, src
        torch.cuda.empty_cache()
    cams = list(range(len(dataset)))

after = gpu_state()
meas = runs[1:] if len(runs) > 1 else runs
med = {k: statistics.median([x[k] for x in meas if x.get(k) is not None])
       for k in ("enc_wall_s", "dec_wall_s", "fps", "psnr", "enc_log_total_MB", "bitstream_MB")
       if any(x.get(k) is not None for x in meas)}
res = dict(repo=args.repo, model_path=MP, n_test_views=len(cams), median=med, runs=runs, extra=extra,
           gpu_before=before, gpu_after=after,
           gpu_shared=bool(before["other_compute_procs"] or len(after["other_compute_procs"]) > 1
                           or before["util_pct"] > 5))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res["median"], indent=1), "gpu_shared:", res["gpu_shared"])
