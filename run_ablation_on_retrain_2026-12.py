import os
import json
import subprocess
import time
import re
import signal

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

PYTHON = "/opt/conda/envs/HAC_env_pytorch2/bin/python"
DATA_ROOT = "/workspace/data"
SEED = 42
CAUSAL_KNN_K = 8
CAUSAL_KNN_HIDDEN_MULT = 2
MLP_GRID_HIDDEN_MULT = 4
ANCHOR_RATE_WEIGHT = 1.0

GPU_ID = int(os.environ.get('GPU_ID', 0))

ABLATION_OUT_ROOT = "outputs/experiments/ablation_extra_2026-12"
LOG_ROOT = "paper/results/ablation_extra_2026-12"

# Same per-dataset settings as run_ablation_extra_2026-12.py / run_ablation_extra3_2026-12.py.
DATASET_CFG = {
    "mipnerf360": dict(voxel_size=0.001, lod=0, uif=16,
                        mask_lr_final=lambda lam: min(0.0005 * lam / 0.001, 0.0015)),
    "nerf_synthetic": dict(voxel_size=0.001, lod=0, uif=4,
                            mask_lr_final=lambda lam: 0.08 * lam),
}

CONFIGS = {
    "ON": [],
}

LAMBDA_TIERS = [[0.003], [0.001, 0.005], [0.002, 0.004]]

SCENES = [("nerf_synthetic", "lego"), ("mipnerf360", "garden")]
if os.environ.get('ONLY_SCENE'):
    _ds, _sc = os.environ['ONLY_SCENE'].split(':')
    SCENES = [(_ds, _sc)]

if os.environ.get('ONLY_LAMBDAS'):
    _only_lams = set(float(x) for x in os.environ['ONLY_LAMBDAS'].split(','))
    LAMBDA_TIERS = [[lam for lam in tier if lam in _only_lams] for tier in LAMBDA_TIERS]
    LAMBDA_TIERS = [tier for tier in LAMBDA_TIERS if tier]


def out_dir_for(dataset, scene, config, lam):
    return f"{ABLATION_OUT_ROOT}/{dataset}/{scene}/{config}/lambda_{lam}"


def run(cmd):
    print(cmd, flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, shell=True)
    elapsed = (time.time() - t0) / 60
    print(f"rc={rc} ({elapsed:.1f} min)", flush=True)
    return rc, elapsed


def _tail_losses(log_path):
    if not os.path.exists(log_path):
        return 0, []
    with open(log_path, 'r', errors='replace') as f:
        content = f.read()
    losses = re.findall(r'Loss=([0-9.eE+-]+|nan)', content)
    iters = re.findall(r'\|\s*(\d+)/30000\s*\[', content)
    last_iter = int(iters[-1]) if iters else 0
    return last_iter, losses


def run_train_with_nan_bailout(cmd, log_path, check_after_iter=1500, poll_sec=15, tail_check=10):
    print(cmd, flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    killed_for_nan = False
    while True:
        try:
            proc.wait(timeout=poll_sec)
            break
        except subprocess.TimeoutExpired:
            last_iter, losses = _tail_losses(log_path)
            if last_iter >= check_after_iter and len(losses) >= tail_check and all(v == 'nan' for v in losses[-tail_check:]):
                print(f"[nan_bailout] detected persistent nan loss at iteration {last_iter} -- "
                      f"killing process group early", flush=True)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                killed_for_nan = True
                break
    elapsed = (time.time() - t0) / 60
    rc = proc.returncode
    print(f"rc={rc} killed_for_nan={killed_for_nan} ({elapsed:.1f} min)", flush=True)
    return rc, elapsed, killed_for_nan


def training_log_ended_in_nan(log_path, tail_check_iters=5):
    _, losses = _tail_losses(log_path)
    if len(losses) < tail_check_iters:
        return False
    return all(v == 'nan' for v in losses[-tail_check_iters:])


def train_cmd(dataset, scene, config, lam, out_dir):
    cfg = DATASET_CFG[dataset]
    flags = CONFIGS[config]
    mask_lr_final = cfg['mask_lr_final'](lam)
    return (
        f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON} train.py -s {DATA_ROOT}/{dataset}/{scene} --eval "
        f"--lod {cfg['lod']} --voxel_size {cfg['voxel_size']} --update_init_factor {cfg['uif']} "
        f"--iterations 30000 -m {out_dir} --lmbda {lam} "
        f"--mask_lr_final {mask_lr_final} --seed {SEED} "
        f"--causal_knn_K {CAUSAL_KNN_K} --causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} "
        f"--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} --anchor_rate_weight {ANCHOR_RATE_WEIGHT} "
        f"{' '.join(flags)} "
        f"> {out_dir}/training.log 2>&1"
    )


def eval_cmd_noacn_int8(dataset, scene, config, lam, out_dir):
    cfg = DATASET_CFG[dataset]
    flags = CONFIGS[config]
    return (
        f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON} eval_quant_variant.py -s {DATA_ROOT}/{dataset}/{scene} --eval "
        f"--lod {cfg['lod']} --voxel_size {cfg['voxel_size']} --update_init_factor {cfg['uif']} "
        f"--causal_knn_K {CAUSAL_KNN_K} --causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} "
        f"--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} --exclude_anchor_cond_norm_size "
        f"{' '.join(flags)} "
        f"-m {out_dir} --iteration 30000 --variant int8 "
        f"--out_json {out_dir}/quant_eval_int8_noacn.json "
        f"> {out_dir}/quant_eval_int8_noacn.log 2>&1"
    )


def record_metadata(dataset, scene, config, lam, out_dir):
    import torch
    meta = dict(dataset=dataset, scene=scene, config=config, lam=lam, out_dir=out_dir)
    ckpt_path = f"{out_dir}/point_cloud/iteration_30000/checkpoint.pth"
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location='cpu')
        ck = sd.get("causal_knn", {}) if isinstance(sd, dict) else {}
        w = ck.get("correction.0.weight") if isinstance(ck, dict) else None
        if w is not None:
            meta['correction_0_weight_shape'] = list(w.shape)
            meta['input_dim'] = int(w.shape[1])
        meta['has_gate_weight'] = ("gate.weight" in ck) if isinstance(ck, dict) else False
    xyz_path = f"{out_dir}/bitstreams/xyz_gpcc.npz"
    if os.path.exists(xyz_path):
        meta['xyz_gpcc_MB'] = os.path.getsize(xyz_path) / 1048576
    reno_path = f"{out_dir}/reno_adapted.pt"
    meta['reno_adapted_exists'] = os.path.exists(reno_path)
    if meta['reno_adapted_exists']:
        meta['reno_adapted_MB'] = os.path.getsize(reno_path) / 1048576
    os.makedirs(LOG_ROOT, exist_ok=True)
    with open(f"{LOG_ROOT}/metadata_on_gpu{GPU_ID}.jsonl", 'a') as f:
        f.write(json.dumps(meta) + "\n")


def main():
    os.makedirs(LOG_ROOT, exist_ok=True)
    jobs = []
    for tier in LAMBDA_TIERS:
        for lam in tier:
            for dataset, scene in SCENES:
                for config in CONFIGS:
                    jobs.append((dataset, scene, config, lam))
    print(f"=== ABLATION ON-RETRAIN (GPU{GPU_ID}) TOTAL JOBS: {len(jobs)} ===", flush=True)

    for i, (dataset, scene, config, lam) in enumerate(jobs, 1):
        out_dir = out_dir_for(dataset, scene, config, lam)
        done_marker = f"{out_dir}/quant_eval_int8_noacn.json"
        if os.path.exists(done_marker):
            print(f"[{i}/{len(jobs)}] {dataset}/{scene}/{config} lambda={lam} already done, skipping", flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)
        print(f"[{i}/{len(jobs)}] TRAIN {dataset}/{scene}/{config} lambda={lam}", flush=True)
        max_attempts = 5
        log_path = f"{out_dir}/training.log"
        rc = 0
        for attempt in range(1, max_attempts + 1):
            rc, train_min, killed_for_nan = run_train_with_nan_bailout(
                train_cmd(dataset, scene, config, lam, out_dir), log_path)
            if killed_for_nan or (rc == 0 and training_log_ended_in_nan(log_path)):
                nan_event = dict(dataset=dataset, scene=scene, config=config, lam=lam,
                                  attempt=attempt, out_dir=out_dir, killed_early=killed_for_nan)
                print(f"[{i}/{len(jobs)}] TRAIN attempt {attempt} ended in persistent NaN loss "
                      f"-- retrying same command/seed", flush=True)
                os.makedirs(LOG_ROOT, exist_ok=True)
                with open(f"{LOG_ROOT}/nan_retries_on_gpu{GPU_ID}.jsonl", 'a') as f:
                    f.write(json.dumps(nan_event) + "\n")
                if attempt < max_attempts:
                    bak = f"{log_path}.nan_attempt{attempt}"
                    if os.path.exists(log_path):
                        os.rename(log_path, bak)
                    continue
                else:
                    rc = 1
            break
        if rc != 0:
            print(f"[{i}/{len(jobs)}] TRAIN FAILED (rc={rc}), see {out_dir}/training.log -- continuing", flush=True)
            continue
        rc_e, em = run(eval_cmd_noacn_int8(dataset, scene, config, lam, out_dir))
        try:
            record_metadata(dataset, scene, config, lam, out_dir)
        except Exception as e:
            print(f"[{i}/{len(jobs)}] metadata recording failed: {e}", flush=True)
        with open(f"{LOG_ROOT}/timing_on_gpu{GPU_ID}.jsonl", 'a') as f:
            f.write(json.dumps(dict(dataset=dataset, scene=scene, config=config, lam=lam,
                                     train_min=round(train_min, 2), eval_min=round(em, 2))) + "\n")

    print(f"=== ABLATION ON-RETRAIN (GPU{GPU_ID}) ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
