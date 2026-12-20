"""Re-render the test views of an official HAC++ checkpoint (HAC-plus-origin).

The official training run renders the decoded model (decoded_version=True,
x_bound from bitstreams) but the PNGs were not kept. This reproduces
render_sets() of HAC-plus-origin/train.py and writes
<model_path>/test/ours_30000/{renders,gt}/NNNNN.png. The mean PSNR is printed so
that it can be checked against results.json.

Usage (HAC_env_pytorch2):
  python render_official_hacpp_test.py <model_path> [<model_path> ...]
"""
import os, sys, re, json
from argparse import Namespace

REPO = "/workspace/HAC-plus-origin"
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch, torchvision
from scene import Scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import prefilter_voxel, render
from utils.image_utils import psnr


def run(model_path):
    model_path = os.path.abspath(model_path)
    cfg = eval(open(os.path.join(model_path, "cfg_args")).read())
    cfg.model_path = model_path
    txt = open(os.path.join(model_path, "outputs.log"), errors="ignore").read()
    hp = {}
    for k, d in (("log2", 13), ("log2_2D", 15), ("n_features", 4)):
        m = re.search(r"[ (,]" + k + r"=(\d+)", txt)
        hp[k] = int(m.group(1)) if m else d
    is_synth = os.path.exists(os.path.join(cfg.source_path, "transforms_train.json"))
    with torch.no_grad():
        g = GaussianModel(cfg.feat_dim, cfg.n_offsets, cfg.voxel_size, cfg.update_depth,
                          cfg.update_init_factor, cfg.update_hierachy_factor, cfg.use_feat_bank,
                          n_features_per_level=hp["n_features"], log2_hashmap_size=hp["log2"],
                          log2_hashmap_size_2D=hp["log2_2D"], decoded_version=True,
                          is_synthetic_nerf=is_synth)
        scene = Scene(cfg, g, load_iteration=-1, shuffle=False)
        g.eval()
        bs = os.path.join(model_path, "bitstreams")
        g.x_bound_min = torch.load(os.path.join(bs, "x_bound_min.pkl")).cuda()
        g.x_bound_max = torch.load(os.path.join(bs, "x_bound_max.pkl")).cuda()
        bg = torch.tensor([1, 1, 1] if cfg.white_background else [0, 0, 0],
                          dtype=torch.float32, device="cuda")
        pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
        out = os.path.join(model_path, "test", f"ours_{scene.loaded_iter}")
        os.makedirs(os.path.join(out, "renders"), exist_ok=True)
        os.makedirs(os.path.join(out, "gt"), exist_ok=True)
        ps = []
        for i, view in enumerate(scene.getTestCameras()):
            mask = prefilter_voxel(view, g, pipe, bg)
            img = torch.clamp(render(view, g, pipe, bg, visible_mask=mask)["render"], 0, 1)
            gt = view.original_image[0:3]
            ps.append(psnr(img, torch.clamp(gt.cuda(), 0, 1)).mean().item())
            torchvision.utils.save_image(img, os.path.join(out, "renders", f"{i:05d}.png"))
            torchvision.utils.save_image(gt, os.path.join(out, "gt", f"{i:05d}.png"))
    ref = json.load(open(os.path.join(model_path, "results.json")))
    ref = list(ref.values())[0]["PSNR"]
    print(f"{model_path}: n={len(ps)} mean PSNR {sum(ps)/len(ps):.3f} (results.json {ref:.3f})", flush=True)


if __name__ == "__main__":
    for mp in sys.argv[1:]:
        run(mp)
