import os
import subprocess
import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['LD_LIBRARY_PATH'] = '/opt/conda/envs/HAC_mamba_env/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# Builds the same three-way ablation set already done for truck (ON full model / context_OFF
# [causal_knn+AnchorCondNorm disabled] / levelgate_OFF [LevelSEGate disabled]), but for the train
# scene, at a single consistent anchor_rate_weight=1.0 (the train.py default -- i.e. no special
# per-lambda aw tuning), so ON and both OFF variants are directly comparable without the aw
# confound. Current HEAD architecture (post dist-gate), capacity matched across all three
# (causal_knn_K=8, causal_knn_hidden_mult=2, mlp_grid_hidden_mult=4).
#
# ON lambda=0.001 at aw=1.0 already exists at
# outputs/experiments/tnt_highrate_anchor_rate_weight/train/aw1.0 (same flags) -- reused instead
# of retraining.
LAMBDAS = [0.001, 0.002, 0.003, 0.004, 0.005]
CAUSAL_KNN_K = 8
CAUSAL_KNN_HIDDEN_MULT = 2
MLP_GRID_HIDDEN_MULT = 4
GPU_ID = 0
RANDOM_SEED = 42
PYTHON_BIN = "/opt/conda/envs/HAC_env_pytorch2/bin/python"
VARIANTS = ['fp32', 'int8']

DATA_BASE = '/workspace/HAC/data/tandt'
SCENE = 'train'
VOXEL_SIZE = 0.01
UPDATE_INIT_FACTOR = 16
LOD = 0

EXISTING_ON_LAMBDA_0001 = "outputs/experiments/tnt_highrate_anchor_rate_weight/train/aw1.0"

CONFIGS = {
    'ON': {
        'dir': 'outputs/experiments/ablation_sweep_train/ON',
        'extra_flags': '',
    },
    'context_OFF': {
        'dir': 'outputs/experiments/ablation_sweep_train/context_OFF',
        'extra_flags': '--no_use_causal_knn --no_use_anchor_cond_norm ',
    },
    'levelgate_OFF': {
        'dir': 'outputs/experiments/ablation_sweep_train/levelgate_OFF',
        'extra_flags': '--no_use_level_gate ',
    },
}

for cfg in CONFIGS.values():
    os.makedirs(cfg['dir'], exist_ok=True)


def train_command(lam, extra_flags, output_path):
    data_path = f"{DATA_BASE}/{SCENE}"
    mask_lr_final = 0.0001 * lam / 0.001
    cmd = (
        f'CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON_BIN} train.py '
        f'-s {data_path} --eval '
        f'--lod {LOD} --voxel_size {VOXEL_SIZE} --update_init_factor {UPDATE_INIT_FACTOR} '
        f'--iterations 30_000 -m {output_path} --lmbda {lam} --mask_lr_final {mask_lr_final} --seed {RANDOM_SEED} '
        f'--causal_knn_K {CAUSAL_KNN_K} '
        f'--causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} '
        f'--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} '
        f'{extra_flags}'
    )
    return cmd


def eval_command(variant, model_path, out_json, extra_flags):
    data_path = f"{DATA_BASE}/{SCENE}"
    cmd = (
        f'CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON_BIN} eval_quant_variant.py '
        f'-s {data_path} --eval '
        f'--lod {LOD} --voxel_size {VOXEL_SIZE} --update_init_factor {UPDATE_INIT_FACTOR} '
        f'--causal_knn_K {CAUSAL_KNN_K} '
        f'--causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} '
        f'--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} '
        f'{extra_flags}'
        f'-m {model_path} --iteration 30000 '
        f'--variant {variant} --quantize_anchor_cond_norm --out_json {out_json}'
    )
    return cmd


def run(cmd, log_file):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    start = time.time()
    with open(log_file, "w") as log:
        result = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode, time.time() - start


def main():
    jobs = []
    for name, cfg in CONFIGS.items():
        for lam in LAMBDAS:
            output_path = f"{cfg['dir']}/lambda_{lam}"
            if name == 'ON' and lam == 0.001:
                jobs.append((name, lam, EXISTING_ON_LAMBDA_0001, cfg['extra_flags'], True))
            else:
                jobs.append((name, lam, output_path, cfg['extra_flags'], False))

    print(f"=== TRAIN PHASE: {len(jobs)} jobs ===", flush=True)
    for i, (name, lam, output_path, extra_flags, is_existing) in enumerate(jobs, 1):
        ckpt = os.path.join(output_path, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
        if os.path.exists(ckpt):
            print(f"[{i}/{len(jobs)}] {name} lambda={lam} already trained, skipping", flush=True)
            continue
        if is_existing:
            print(f"[{i}/{len(jobs)}] {name} lambda={lam} MISSING existing checkpoint at {output_path}!", flush=True)
            continue
        cmd = train_command(lam, extra_flags, output_path)
        print(f"[{i}/{len(jobs)}] TRAIN {name} lambda={lam}\n{cmd}", flush=True)
        rc, elapsed = run(cmd, f"{output_path}/training.log")
        print(f"[{i}/{len(jobs)}] done rc={rc} ({elapsed/60:.1f} min)", flush=True)
        if rc != 0:
            print(f"[{i}/{len(jobs)}] TRAIN FAILED, see {output_path}/training.log", flush=True)

    print(f"\n=== EVAL PHASE ===", flush=True)
    eval_jobs = [(name, lam, output_path, extra_flags) for (name, lam, output_path, extra_flags, _) in jobs for _ in [0]]
    eval_list = []
    for (name, lam, output_path, extra_flags, _) in jobs:
        for v in VARIANTS:
            eval_list.append((name, lam, output_path, extra_flags, v))

    for i, (name, lam, model_path, extra_flags, variant) in enumerate(eval_list, 1):
        out_json = f"{model_path}/quant_eval_{variant}.json"
        if os.path.exists(out_json):
            print(f"[{i}/{len(eval_list)}] {name} lambda={lam} variant={variant} already evaluated, skipping", flush=True)
            continue
        ckpt = os.path.join(model_path, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
        if not os.path.exists(ckpt):
            print(f"[{i}/{len(eval_list)}] {name} lambda={lam} variant={variant} SKIPPED (no checkpoint)", flush=True)
            continue
        cmd = eval_command(variant, model_path, out_json, extra_flags)
        print(f"[{i}/{len(eval_list)}] EVAL {name} lambda={lam} variant={variant}", flush=True)
        rc, elapsed = run(cmd, f"{model_path}/quant_eval_{variant}.log")
        print(f"[{i}/{len(eval_list)}] done rc={rc} ({elapsed/60:.1f} min)", flush=True)

    print("\n=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
