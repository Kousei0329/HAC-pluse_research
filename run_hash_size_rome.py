"""HAC++ official: rome with a larger 3D hash table (--log2 15 / 17), lambda 0.003, 0.001, 0.005.

Same command as run_db_bungee_mip360_official_lowhigh.py (bungeenerf rome) except --log2 and the
output directory. log2=13 is the existing run (outputs/db_bungee_mip360_official_lowhigh and
outputs/bungeenerf_midlambda_official). For reviewer concern M1 (hash collision vs. improvement).
"""
import os
import subprocess
import time
import json

PYTHON_BIN = "/opt/conda/envs/HAC_plux_env/bin/python"
GPU_ID = int(os.environ.get("GPU_ID", 0))
DATA = "/workspace/HAC/data/bungeenerf/rome"
OUT = "outputs/hash_size_rome_2026-12"
JOBS = [(l2, lam) for lam in (0.003, 0.001, 0.005) for l2 in (15, 17)]


def main():
    os.makedirs(OUT, exist_ok=True)
    for i, (l2, lam) in enumerate(JOBS, 1):
        out = f"{OUT}/log2_{l2}/lambda_{lam}"
        if os.path.exists(f"{out}/results.json"):
            print(f"[{i}/{len(JOBS)}] log2={l2} lambda={lam} done, skip", flush=True)
            continue
        mask_lr_final = 0.0001 * lam / 0.001
        cmd = (f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON_BIN} train.py -s {DATA} --eval "
               f"--lod 30 --voxel_size 0 --update_init_factor 128 --iterations 30_000 "
               f"-m {out} --lmbda {lam} --mask_lr_final {mask_lr_final} --log2 {l2}")
        os.makedirs(out, exist_ok=True)
        print(f"[{i}/{len(JOBS)}] {cmd}", flush=True)
        t0 = time.time()
        with open(f"{out}/training.log", "w") as f:
            rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        print(f"  rc={rc} ({dt:.1f} min)", flush=True)
        with open(f"{OUT}/timing.jsonl", "a") as f:
            f.write(json.dumps(dict(log2=l2, lam=lam, rc=rc, minutes=dt)) + "\n")


if __name__ == "__main__":
    main()
