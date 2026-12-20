"""Measure hash-collision rate and anchor density for every HAC+ baseline scene.

Reads each run's own training settings (log2, log2_2D, voxel_size) from outputs.log,
then reuses the analyzer functions in /workspace/HAC-plus/analyze_hash_collisions.py.
"""
import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, "/workspace/HAC-plus")
import analyze_hash_collisions as A  # noqa: E402

ROOT = "/workspace/HAC-plus/outputs/experiments/hacplus_baseline_5pt"
LAMBDA = sys.argv[1] if len(sys.argv) > 1 else "0.003"
OUT = sys.argv[2]

rows = []
for run in sorted(glob.glob(f"{ROOT}/*/*/lambda_{LAMBDA}")):
    dataset, scene = run.split("/")[-3], run.split("/")[-2]
    log = open(os.path.join(run, "outputs.log"), errors="ignore").read()
    ns = re.search(r"args: Namespace\((.*?)\)\n", log).group(1)
    get = lambda k: re.search(rf"\b{k}=([0-9.e-]+)", ns).group(1)
    log2, log2_2d, voxel = int(get("log2")), int(get("log2_2D")), float(get("voxel_size"))
    if voxel <= 0:  # auto voxel (bungeenerf): fall back to a fine grid for integerization
        voxel = 0.001
    plys = sorted(glob.glob(f"{run}/point_cloud/*/point_cloud.ply"))
    if not plys:
        print("skip (no ply):", run); continue
    ply = plys[-1]
    xyz = A.load_anchors(ply)
    a_int = np.round(xyz / voxel).astype(np.int64)
    a_int -= a_int.min(axis=0)
    aabb = a_int.max(axis=0) - a_int.min(axis=0) + 1
    per_level = []
    tot_c = tot_k = 0
    for res in A.RESOLUTIONS_3D:
        coords = [tuple(r) for r in (a_int * (res / aabb)).astype(np.int64)]
        s = A.analyze_level_3d(coords, res, log2)
        per_level.append(round(100 * s["collision_rate"], 2))
        tot_c += s["colliding_corners"]; tot_k += s["unique_corners"]
    # density: anchors per occupied finest-level (L11) cell
    res = A.RESOLUTIONS_3D[-1]
    cells = np.unique((a_int * (res / aabb)).astype(np.int64), axis=0).shape[0]
    row = dict(dataset=dataset, scene=scene, lam=LAMBDA, log2=log2, log2_2D=log2_2d,
               voxel_size=float(get("voxel_size")), n_anchors=int(len(xyz)),
               occupied_L11_cells=int(cells), anchors_per_L11_cell=round(len(xyz) / cells, 3),
               collision_L11=per_level[-1], collision_all_levels=round(100 * tot_c / tot_k, 2),
               collision_per_level=per_level)
    rows.append(row)
    print(f"{dataset:15s} {scene:10s} N={len(xyz):>8,} anchors/L11cell={row['anchors_per_L11_cell']:6.2f} "
          f"L11={row['collision_L11']:6.2f}% all={row['collision_all_levels']:6.2f}% (log2={log2}, voxel={row['voxel_size']})",
          flush=True)

json.dump(rows, open(OUT, "w"), indent=1)
print("saved", OUT)
