import os
import subprocess
import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['LD_LIBRARY_PATH'] = '/opt/conda/envs/HAC_mamba_env/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# Re-evaluates the shrunk_causalknn_bungee_mip360_midlambda checkpoints (lambda=0.002/0.003/0.004,
# the source data for the paper's appendix tab:generalization-outdoor BD-Rate table) with the
# estimate_final_bits() median-clamp-center fix (commit 058f253), which the previous eval of these
# exact checkpoints predates. Existing quant_eval_{fp32,int8}.json files are overwritten in place.
CAUSAL_KNN_K = 8
CAUSAL_KNN_HIDDEN_MULT = 2
MLP_GRID_HIDDEN_MULT = 4
GPU_ID = 0
PYTHON_BIN = "/opt/conda/envs/HAC_env_pytorch2/bin/python"
VARIANTS = ['fp32', 'int8']
LAMBDAS = [0.002, 0.003, 0.004]

DATASET_CONFIGS = {
    'bungeenerf': {
        'scenes': ['amsterdam', 'bilbao', 'hollywood', 'pompidou', 'quebec', 'rome'],
        'data_base': '/workspace/HAC/data/bungeenerf',
        'voxel_size': 0,
        'update_init_factor': 128,
        'lod': 30,
    },
    'mipnerf360': {
        'scenes': ['bicycle', 'garden', 'stump', 'room', 'counter', 'kitchen', 'bonsai'],
        'data_base': '/workspace/HAC/data/mipnerf360',
        'voxel_size': 0.001,
        'update_init_factor': 16,
        'lod': 0,
    },
}

EXPERIMENT_DIR = "outputs/experiments/shrunk_causalknn_bungee_mip360_midlambda"


def eval_command(scene, dataset_name, lmbda, variant, model_path, out_json):
    cfg = DATASET_CONFIGS[dataset_name]
    data_path = f"{cfg['data_base']}/{scene}"
    cmd = (
        f'CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON_BIN} eval_quant_variant.py '
        f'-s {data_path} --eval '
        f'--lod {cfg["lod"]} --voxel_size {cfg["voxel_size"]} --update_init_factor {cfg["update_init_factor"]} '
        f'--causal_knn_K {CAUSAL_KNN_K} '
        f'--causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} '
        f'--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} '
        f'-m {model_path} --iteration 30000 '
        f'--variant {variant} --out_json {out_json}'
    )
    return cmd


def run(cmd, log_file):
    start = time.time()
    with open(log_file, "w") as log:
        result = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode, time.time() - start


def main():
    jobs = []
    for ds, cfg in DATASET_CONFIGS.items():
        for sc in cfg['scenes']:
            for lmbda in LAMBDAS:
                model_path = f"{EXPERIMENT_DIR}/{ds}/{sc}/lambda_{lmbda}"
                ckpt = os.path.join(model_path, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
                if not os.path.exists(ckpt):
                    print(f"SKIP {ds}/{sc}/lambda_{lmbda}: no checkpoint (known OOM)", flush=True)
                    continue
                for variant in VARIANTS:
                    jobs.append((ds, sc, lmbda, variant, model_path))

    print(f"=== RE-EVAL: {len(jobs)} jobs ===", flush=True)
    for i, (ds, sc, lmbda, variant, model_path) in enumerate(jobs, 1):
        out_json = f"{model_path}/quant_eval_{variant}.json"
        old_size = None
        if os.path.exists(out_json):
            import json
            try:
                old_size = json.load(open(out_json))['total_size_MB']
            except Exception:
                pass
        cmd = eval_command(sc, ds, lmbda, variant, model_path, out_json)
        rc, elapsed = run(cmd, f"{model_path}/quant_eval_{variant}_rerun.log")
        new_size = None
        if rc == 0 and os.path.exists(out_json):
            import json
            try:
                new_size = json.load(open(out_json))['total_size_MB']
            except Exception:
                pass
        flag = ""
        if old_size is not None and new_size is not None and abs(old_size - new_size) > 0.05:
            flag = f"  *** CHANGED: {old_size} -> {new_size} ***"
        print(f"[{i}/{len(jobs)}] {ds}/{sc}/lambda_{lmbda}/{variant} rc={rc} ({elapsed:.1f}s) old={old_size} new={new_size}{flag}", flush=True)

    print("\n=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
