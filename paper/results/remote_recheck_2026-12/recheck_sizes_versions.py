"""
Read-only audit script: re-measures transmitted size (using the actual xyz_gpcc.npz
bitstream instead of the estimate_final_bits_log guess) and inventories the causal_knn
checkpoint version for every official CARL-GS checkpoint used in the paper.

Does NOT retrain, does NOT edit any existing file. Writes only under
paper/results/remote_recheck_2026-12/.
"""
import json
import os
import re
import sys

import numpy as np
import torch

REPO = "/workspace"
OUT_DIR = os.path.join(REPO, "paper/results/remote_recheck_2026-12")
ACN_INT8_OVERHEAD_MB = 1.4026  # empirically confirmed on db/drjohnson/lambda_0.003

DB_SCENES = ["drjohnson", "playroom"]
NF_SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "ship", "mic"]
LAMBDAS_5 = [0.001, 0.002, 0.003, 0.004, 0.005]
BUNGEE_SCENES = ["amsterdam", "bilbao", "hollywood", "pompidou", "quebec", "rome"]
MIP360_SCENES = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
LAMBDAS_2 = [0.001, 0.005]

BUNGEE_MIP360_ROOT = os.path.join(
    REPO, "hac_outputs/experiments/shrunk_causalknn_bungee_mip360_2026-10-15_07-09-07"
)


def candidate_dirs_db(scene, lam):
    dirs = [f"outputs/experiments/carl_full_mid3_4scenes/db/{scene}/lambda_{lam}"]
    if abs(lam - 0.005) < 1e-9:
        dirs.insert(0, f"outputs/experiments/carl_full_mid3_4scenes_seed45check/db/{scene}/lambda_0.005")
    return [os.path.join(REPO, d) for d in dirs]


def candidate_dirs_nf(scene, lam):
    return [os.path.join(REPO, f"outputs/experiments/carl_full_mid3_4scenes/nerf_synthetic/{scene}/lambda_{lam}")]


def candidate_dirs_bungee(scene, lam):
    return [os.path.join(BUNGEE_MIP360_ROOT, f"bungeenerf/{scene}/lambda_{lam}")]


def candidate_dirs_mip360(scene, lam):
    return [os.path.join(BUNGEE_MIP360_ROOT, f"mipnerf360/{scene}/lambda_{lam}")]


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def parse_anchor_mb(estimate_log):
    if not estimate_log:
        return None
    m = re.search(r"anchor ([\d.]+)", estimate_log)
    return float(m.group(1)) if m else None


def parse_namespace_field(training_log_path, field):
    if not os.path.exists(training_log_path):
        return None
    with open(training_log_path, "rb") as f:
        head = f.read(20000).decode("utf-8", errors="ignore")
    m = re.search(rf"{field}=([^\s,)]+)", head)
    return m.group(1) if m else None


def find_checkpoint(d):
    pc_dir = os.path.join(d, "point_cloud")
    if not os.path.isdir(pc_dir):
        return None
    iters = sorted(
        (int(x.split("_")[1]) for x in os.listdir(pc_dir) if x.startswith("iteration_")),
        reverse=True,
    )
    for it in iters:
        cand = os.path.join(pc_dir, f"iteration_{it}", "checkpoint.pth")
        if os.path.exists(cand):
            return cand
    return None


def numel_dict(d):
    return sum(v.numel() for v in d.values() if hasattr(v, "numel"))


def inspect_checkpoint(ckpt_path):
    info = {"checkpoint_path": os.path.relpath(ckpt_path, REPO)}
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        info["error"] = str(e)
        return info
    ck = ckpt.get("causal_knn")
    if ck is not None and "correction.0.weight" in ck:
        info["correction0_shape"] = list(ck["correction.0.weight"].shape)
        info["input_dim"] = ck["correction.0.weight"].shape[1]
    info["has_gate_weight"] = bool(ck is not None and "gate.weight" in ck)
    info["has_anchor_cond_norm"] = "anchor_cond_norm" in ckpt
    if info["has_anchor_cond_norm"]:
        info["anchor_cond_norm_numel"] = numel_dict(ckpt["anchor_cond_norm"])
    non_acn_keys = ["opacity_mlp", "cov_mlp", "color_mlp", "grid_mlp", "deform_mlp", "causal_knn"]
    info["non_acn_numel"] = sum(numel_dict(ckpt[k]) for k in non_acn_keys if k in ckpt)
    return info


def measure_checkpoint_dir(d):
    """Returns dict with old/new size breakdown + psnr for one checkpoint directory, or None if unusable."""
    int8_json = load_json(os.path.join(d, "quant_eval_int8.json"))
    int8_noacn_json = load_json(os.path.join(d, "quant_eval_int8_noacn.json"))
    if int8_json is None and int8_noacn_json is None:
        return None

    # pick the "old size" source: prefer the ACN-included (plain int8) file (per task def);
    # fall back to the _noacn one if that's all that exists.
    src = int8_json if int8_json is not None else int8_noacn_json
    old_total = src["total_size_MB"]
    old_mlp = src["mlp_size_MB"]
    old_psnr = src["psnr"]
    old_anchor = parse_anchor_mb(src.get("estimate_final_bits_log"))

    acn_included = False
    acn_adjust_note = "no _noacn counterpart on disk"
    old_total_acn_excluded = old_total
    if int8_json is not None and int8_noacn_json is not None:
        mlp_diff = int8_json["mlp_size_MB"] - int8_noacn_json["mlp_size_MB"]
        if abs(mlp_diff - ACN_INT8_OVERHEAD_MB) < 0.05:
            acn_included = True
            old_total_acn_excluded = old_total - ACN_INT8_OVERHEAD_MB
            acn_adjust_note = f"ACN included (mlp diff={mlp_diff:.4f}MB); subtracted {ACN_INT8_OVERHEAD_MB}MB"
        else:
            acn_adjust_note = f"mlp diff={mlp_diff:.4f}MB (not ~1.40MB) -- unexpected, no adjustment applied"

    bitstream = os.path.join(d, "bitstreams", "xyz_gpcc.npz")
    actual_anchor_mb = None
    gpcc_voxel_size = None
    if os.path.exists(bitstream):
        actual_anchor_mb = os.path.getsize(bitstream) / 1048576.0
        try:
            npz = np.load(bitstream, allow_pickle=True)
            if "voxel_size" in npz.files:
                gpcc_voxel_size = float(npz["voxel_size"])
        except Exception:
            pass

    reno_path = os.path.join(d, "reno_adapted.pt")
    reno_exists = os.path.exists(reno_path)
    reno_size_mb = os.path.getsize(reno_path) / 1048576.0 if reno_exists else None

    new_total = None
    if old_anchor is not None and actual_anchor_mb is not None:
        new_total = old_total_acn_excluded - old_anchor + actual_anchor_mb

    return {
        "dir": os.path.relpath(d, REPO),
        "old_total_MB": round(old_total, 4),
        "acn_included_in_old": acn_included,
        "acn_adjust_note": acn_adjust_note,
        "old_total_acn_excluded_MB": round(old_total_acn_excluded, 4),
        "old_estimated_anchor_MB": old_anchor,
        "actual_xyz_gpcc_MB": round(actual_anchor_mb, 6) if actual_anchor_mb is not None else None,
        "gpcc_voxel_size": gpcc_voxel_size,
        "reno_adapted_exists": reno_exists,
        "reno_adapted_size_MB": round(reno_size_mb, 4) if reno_size_mb is not None else None,
        "new_total_MB": round(new_total, 4) if new_total is not None else None,
        "psnr": old_psnr,
        "old_mlp_size_MB": round(old_mlp, 4),
    }


def match_official_psnr(cands, official_psnr, tol=1e-3):
    for d in cands:
        if not os.path.isdir(d):
            continue
        m = measure_checkpoint_dir(d)
        if m is None:
            continue
        if official_psnr is None or abs(m["psnr"] - official_psnr) < tol:
            return d, m
    return None, None


def main():
    main_json = load_json(os.path.join(REPO, "paper/results/carl_on_partb_db_nf_full5pt.json"))
    bungee_json = load_json(os.path.join(REPO, "paper/results/bungeenerf_mip360_quant_eval.json"))

    rows = []
    checkpoints_for_task2 = []  # (dataset, scene, lam, dir)
    unresolved = []

    # db
    for scene in DB_SCENES:
        for lam in LAMBDAS_5:
            key = f"db/{scene}/lambda_{lam}"
            official = main_json["per_scene"].get(key, {}).get("int8_noacn", {})
            official_psnr = official.get("psnr")
            d, m = match_official_psnr(candidate_dirs_db(scene, lam), official_psnr)
            if d is None:
                unresolved.append(("db", scene, lam, "no dir matched official psnr", candidate_dirs_db(scene, lam)))
                continue
            m.update(dataset="db", scene=scene, lam=lam, official_psnr=official_psnr)
            rows.append(m)
            checkpoints_for_task2.append(("db", scene, lam, d))

    # nf
    for scene in NF_SCENES:
        for lam in LAMBDAS_5:
            key = f"nerf_synthetic/{scene}/lambda_{lam}"
            official = main_json["per_scene"].get(key, {}).get("int8_noacn", {})
            official_psnr = official.get("psnr")
            d, m = match_official_psnr(candidate_dirs_nf(scene, lam), official_psnr)
            if d is None:
                unresolved.append(("nf", scene, lam, "no dir matched official psnr", candidate_dirs_nf(scene, lam)))
                continue
            m.update(dataset="nf", scene=scene, lam=lam, official_psnr=official_psnr)
            rows.append(m)
            checkpoints_for_task2.append(("nf", scene, lam, d))

    # bungee / mip360
    bungee_lookup = {}
    for e in bungee_json:
        bungee_lookup[(e["dataset"], e["scene"], e["lambda"])] = e["int8"]["psnr"]

    for scene in BUNGEE_SCENES:
        for lam in LAMBDAS_2:
            official_psnr = bungee_lookup.get(("bungeenerf", scene, lam))
            d, m = match_official_psnr(candidate_dirs_bungee(scene, lam), official_psnr)
            if d is None:
                unresolved.append(("bungeenerf", scene, lam, "no dir matched official psnr", candidate_dirs_bungee(scene, lam)))
                continue
            m.update(dataset="bungeenerf", scene=scene, lam=lam, official_psnr=official_psnr)
            rows.append(m)
            checkpoints_for_task2.append(("bungeenerf", scene, lam, d))

    for scene in MIP360_SCENES:
        for lam in LAMBDAS_2:
            official_psnr = bungee_lookup.get(("mipnerf360", scene, lam))
            d, m = match_official_psnr(candidate_dirs_mip360(scene, lam), official_psnr)
            if d is None:
                unresolved.append(("mipnerf360", scene, lam, "no dir matched official psnr", candidate_dirs_mip360(scene, lam)))
                continue
            m.update(dataset="mipnerf360", scene=scene, lam=lam, official_psnr=official_psnr)
            rows.append(m)
            checkpoints_for_task2.append(("mipnerf360", scene, lam, d))

    # task 2: checkpoint version inventory
    version_rows = []
    for dataset, scene, lam, d in checkpoints_for_task2:
        ckpt_path = find_checkpoint(d)
        info = {"dataset": dataset, "scene": scene, "lam": lam, "dir": os.path.relpath(d, REPO)}
        if ckpt_path is None:
            info["error"] = "no checkpoint.pth found"
            version_rows.append(info)
            continue
        info.update(inspect_checkpoint(ckpt_path))
        training_log = os.path.join(d, "training.log")
        for field in ["causal_knn_K", "causal_knn_hidden_mult", "mlp_grid_hidden_mult", "anchor_rate_weight", "seed", "voxel_size"]:
            info[field] = parse_namespace_field(training_log, field)
        version_rows.append(info)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "task1_sizes.json"), "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "task2_versions.json"), "w") as f:
        json.dump(version_rows, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "unresolved.json"), "w") as f:
        json.dump(unresolved, f, indent=2, ensure_ascii=False)

    print(f"rows={len(rows)} unresolved={len(unresolved)}")
    for u in unresolved:
        print("UNRESOLVED:", u[:4])


if __name__ == "__main__":
    main()
