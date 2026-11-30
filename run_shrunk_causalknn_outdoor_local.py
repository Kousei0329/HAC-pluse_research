import os
import subprocess
import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['LD_LIBRARY_PATH'] = '/opt/conda/envs/HAC_mamba_env/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# Local-machine (16GB) follow-up to run_shrunk_causalknn_mip360_indoor_local.py, covering the
# scenes that script deliberately left out: the 2 remaining Mip-NeRF360 scenes (garden, stump --
# outdoor/unbounded, same risk class as bicycle, which OOM'd on this box) and the 5 BungeeNeRF
# scenes other than amsterdam (which already OOM'd locally in generalization_K8_fp16_2026-09-18).
# bicycle, amsterdam (OOM-confirmed) and counter (NaN-divergence bug) are intentionally excluded --
# this script just attempts the remaining unknowns and lets OOM/failure fall through to rc!=0,
# same skip-ahead behavior as the indoor script. Same architecture + workflow as
# run_shrunk_causalknn_bungee_mip360.py (the 24GB machine's script) so results merge into the
# same table.
LAMBDAS = [0.001, 0.005]
CAUSAL_KNN_K = 8
CAUSAL_KNN_HIDDEN_MULT = 2
MLP_GRID_HIDDEN_MULT = 4
GPU_ID = 0
RANDOM_SEED = 42
PYTHON_BIN = "/opt/conda/envs/HAC_env_pytorch2/bin/python"
VARIANTS = ['fp32', 'int8']

DATASET_CONFIGS = {
    'bungeenerf': {
        'scenes': ['bilbao', 'hollywood', 'pompidou', 'quebec', 'rome'],
        'data_base': '/workspace/HAC/data/bungeenerf',
        'voxel_size': 0,
        'mask_lr_final_base': 0.0001,
        'mask_lr_final_max': None,
        'update_init_factor': 128,
        'lod': 30,
    },
    'mipnerf360': {
        'scenes': ['garden', 'stump'],
        'data_base': '/workspace/HAC/data/mipnerf360',
        'voxel_size': 0.001,
        'mask_lr_final_base': 0.0005,
        'mask_lr_final_max': 0.0015,
        'update_init_factor': 16,
        'lod': 0,
    },
}
ACTIVE_DATASETS = ['bungeenerf', 'mipnerf360']

EXPERIMENT_DIR = "outputs/experiments/shrunk_causalknn_outdoor_local"
os.makedirs(EXPERIMENT_DIR, exist_ok=True)


def resolve_active_scenes():
    return [(ds, sc) for ds in ACTIVE_DATASETS for sc in DATASET_CONFIGS[ds]['scenes']]


def train_command(lmbda, scene, dataset_name, gpu_id, seed):
    cfg = DATASET_CONFIGS[dataset_name]
    mask_lr_final = cfg['mask_lr_final_base'] * lmbda / 0.001
    if cfg['mask_lr_final_max'] is not None:
        mask_lr_final = min(mask_lr_final, cfg['mask_lr_final_max'])
    data_path = f"{cfg['data_base']}/{scene}"
    output_path = f"{EXPERIMENT_DIR}/{dataset_name}/{scene}/lambda_{lmbda}"
    cmd = (
        f'CUDA_VISIBLE_DEVICES={gpu_id} {PYTHON_BIN} train.py '
        f'-s {data_path} --eval '
        f'--lod {cfg["lod"]} --voxel_size {cfg["voxel_size"]} --update_init_factor {cfg["update_init_factor"]} '
        f'--iterations 30_000 -m {output_path} --lmbda {lmbda} --mask_lr_final {mask_lr_final} --seed {seed} '
        f'--causal_knn_K {CAUSAL_KNN_K} '
        f'--causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} '
        f'--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} '
    )
    return cmd, output_path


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
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    start = time.time()
    with open(log_file, "w") as log:
        result = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode, time.time() - start


def main():
    active_scenes = resolve_active_scenes()
    train_jobs = [(ds, sc, lmbda) for ds, sc in active_scenes for lmbda in LAMBDAS]

    print(f"=== TRAIN PHASE: {len(train_jobs)} jobs ===", flush=True)
    for i, (ds, sc, lmbda) in enumerate(train_jobs, 1):
        cmd, output_path = train_command(lmbda, sc, ds, GPU_ID, RANDOM_SEED)
        ckpt = os.path.join(output_path, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
        if os.path.exists(ckpt):
            print(f"[{i}/{len(train_jobs)}] {ds}/{sc}/lambda_{lmbda} already trained, skipping", flush=True)
            continue
        print(f"[{i}/{len(train_jobs)}] TRAIN {ds}/{sc}/lambda_{lmbda}\n{cmd}", flush=True)
        rc, elapsed = run(cmd, f"{output_path}/training.log")
        print(f"[{i}/{len(train_jobs)}] done rc={rc} ({elapsed/60:.1f} min)", flush=True)
        if rc != 0:
            print(f"[{i}/{len(train_jobs)}] TRAIN FAILED, see {output_path}/training.log", flush=True)

    print(f"\n=== EVAL PHASE ===", flush=True)
    eval_jobs = [(ds, sc, lmbda, v) for ds, sc in active_scenes for lmbda in LAMBDAS for v in VARIANTS]
    for i, (ds, sc, lmbda, variant) in enumerate(eval_jobs, 1):
        model_path = f"{EXPERIMENT_DIR}/{ds}/{sc}/lambda_{lmbda}"
        out_json = f"{model_path}/quant_eval_{variant}.json"
        if os.path.exists(out_json):
            print(f"[{i}/{len(eval_jobs)}] {ds}/{sc}/lambda_{lmbda} variant={variant} already evaluated, skipping", flush=True)
            continue
        cmd = eval_command(sc, ds, lmbda, variant, model_path, out_json)
        print(f"[{i}/{len(eval_jobs)}] EVAL {ds}/{sc}/lambda_{lmbda} variant={variant}", flush=True)
        rc, elapsed = run(cmd, f"{model_path}/quant_eval_{variant}.log")
        print(f"[{i}/{len(eval_jobs)}] done rc={rc} ({elapsed/60:.1f} min)", flush=True)

    print("\n=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
