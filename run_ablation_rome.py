import os
import json
import subprocess
import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0;8.6;8.9'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

PYTHON = "/opt/conda/envs/HAC_env_pytorch2/bin/python"
DATA_PATH = "/workspace/data/bungeenerf/rome"
SEED = 42
CAUSAL_KNN_K = 8
CAUSAL_KNN_HIDDEN_MULT = 2
MLP_GRID_HIDDEN_MULT = 4
ANCHOR_RATE_WEIGHT = 1.0
VOXEL_SIZE = 0.0
LOD = 30
UIF = 128

GPU_ID = int(os.environ.get('GPU_ID', 0))

ON_OUT_ROOT = "outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome"
ABLATION_OUT_ROOT = "outputs/experiments/ablation_rome_2026-12"
LOG_ROOT = "paper/results/ablation_rome_2026-12"

LAMBDA_ORDER = [0.003, 0.001, 0.005, 0.002, 0.004]
if os.environ.get('LAMBDAS'):
    LAMBDA_ORDER = [float(x) for x in os.environ['LAMBDAS'].split(',')]

CONFIGS = {
    "ON": [],
    "context_OFF": ["--no_use_causal_knn", "--no_use_anchor_cond_norm"],
    "causal_knn_OFF": ["--no_use_causal_knn"],
    "levelgate_OFF": ["--no_use_level_gate"],
    "anchor_cond_norm_OFF": ["--no_use_anchor_cond_norm"],
    "reno_OFF": ["--no_use_reno", "--no_train_reno"],
}

# "dataset:scene" style job spec via env var, here just a list of config names for this GPU
CONFIG_SPEC = os.environ['CONFIGS']  # e.g. "ON,context_OFF,levelgate_OFF"
JOBS_CONFIGS = CONFIG_SPEC.split(',')


def mask_lr_final(lam):
    return 0.0001 * lam / 0.001


def out_dir_for(config, lam):
    if config == "ON":
        return f"{ON_OUT_ROOT}/lambda_{lam}"
    return f"{ABLATION_OUT_ROOT}/{config}/lambda_{lam}"


def run(cmd):
    print(cmd, flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, shell=True)
    elapsed = (time.time() - t0) / 60
    print(f"rc={rc} ({elapsed:.1f} min)", flush=True)
    return rc, elapsed


def _tail_losses(log_path, re_mod):
    """Returns (last_iteration_seen, [recent Loss= values up to tail_check]). tqdm only emits a
    "Loss=" print roughly once per ~50-100 training iterations (not once per iteration), so the
    iteration number parsed from the "N/30000" progress fraction -- not the count of "Loss="
    matches -- is what must be compared against check_after_iter."""
    if not os.path.exists(log_path):
        return 0, []
    with open(log_path, 'r', errors='replace') as f:
        content = f.read()
    losses = re_mod.findall(r'Loss=([0-9.eE+-]+|nan)', content)
    iters = re_mod.findall(r'\|\s*(\d+)/30000\s*\[', content)
    last_iter = int(iters[-1]) if iters else 0
    return last_iter, losses


def run_train_with_nan_bailout(cmd, log_path, check_after_iter=1500, poll_sec=15, tail_check=10):
    """Occasionally (observed directly on this rome scene: identical command+seed+env reruns in
    isolation trained cleanly, so this is not seed-deterministic) a non-finite gradient appears
    within the first few iterations that train.py's own recovery ("skipped optimizer step and
    zeroed N non-finite entries") fails to actually clear -- once Adam's running moment estimates
    are poisoned by nan they stay nan forever (nan propagates through every subsequent update), so
    loss prints as nan for every remaining iteration for the rest of the 30000-iteration run (the
    process still exits rc=0). Polling the log and killing early once this state is confirmed
    (rather than waiting ~30 min for the full run to finish) saves most of the wasted GPU time
    before the caller retries the identical command.
    """
    import re
    print(cmd, flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    killed_for_nan = False
    while True:
        try:
            proc.wait(timeout=poll_sec)
            break
        except subprocess.TimeoutExpired:
            last_iter, losses = _tail_losses(log_path, re)
            if last_iter >= check_after_iter and len(losses) >= tail_check and all(v == 'nan' for v in losses[-tail_check:]):
                print(f"[nan_bailout] detected persistent nan loss at iteration {last_iter} -- "
                      f"killing process group early", flush=True)
                import signal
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
    import re
    _, losses = _tail_losses(log_path, re)
    if len(losses) < tail_check_iters:
        return False
    return all(v == 'nan' for v in losses[-tail_check_iters:])


def train_cmd(config, lam, out_dir):
    flags = CONFIGS[config]
    return (
        f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON} train.py -s {DATA_PATH} --eval "
        f"--lod {LOD} --voxel_size {VOXEL_SIZE} --update_init_factor {UIF} "
        f"--iterations 30000 -m {out_dir} --lmbda {lam} "
        f"--mask_lr_final {mask_lr_final(lam)} --seed {SEED} "
        f"--causal_knn_K {CAUSAL_KNN_K} --causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} "
        f"--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} --anchor_rate_weight {ANCHOR_RATE_WEIGHT} "
        f"{' '.join(flags)} "
        f"> {out_dir}/training.log 2>&1"
    )


def eval_cmd_noacn_int8(config, lam, out_dir):
    # eval_quant_variant.py has no --train_reno concept (nothing is fine-tuned at eval time), so
    # --no_train_reno (train.py-only) must be dropped here even though it's needed for train_cmd.
    flags = [f for f in CONFIGS[config] if f != "--no_train_reno"]
    return (
        f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON} eval_quant_variant.py -s {DATA_PATH} --eval "
        f"--lod {LOD} --voxel_size {VOXEL_SIZE} --update_init_factor {UIF} "
        f"--causal_knn_K {CAUSAL_KNN_K} --causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} "
        f"--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} --exclude_anchor_cond_norm_size "
        f"{' '.join(flags)} "
        f"-m {out_dir} --iteration 30000 --variant int8 "
        f"--out_json {out_dir}/quant_eval_int8_noacn.json "
        f"> {out_dir}/quant_eval_int8_noacn.log 2>&1"
    )


def eval_cmd_full(config, lam, out_dir, variant, noacn):
    """Only used for ON, to match request-2's full 4-variant evaluation convention."""
    flags = CONFIGS[config]
    exclude_flag = "--exclude_anchor_cond_norm_size " if noacn else ""
    suffix = "_noacn" if noacn else ""
    return (
        f"CUDA_VISIBLE_DEVICES={GPU_ID} {PYTHON} eval_quant_variant.py -s {DATA_PATH} --eval "
        f"--lod {LOD} --voxel_size {VOXEL_SIZE} --update_init_factor {UIF} "
        f"--causal_knn_K {CAUSAL_KNN_K} --causal_knn_hidden_mult {CAUSAL_KNN_HIDDEN_MULT} "
        f"--mlp_grid_hidden_mult {MLP_GRID_HIDDEN_MULT} {exclude_flag}"
        f"{' '.join(flags)} "
        f"-m {out_dir} --iteration 30000 --variant {variant} "
        f"--out_json {out_dir}/quant_eval_{variant}{suffix}.json "
        f"> {out_dir}/quant_eval_{variant}{suffix}.log 2>&1"
    )


def record_metadata(config, lam, out_dir):
    import torch
    meta = dict(config=config, lam=lam, out_dir=out_dir)
    ckpt_path = f"{out_dir}/point_cloud/iteration_30000/checkpoint.pth"
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location='cpu')
        state = sd[0] if isinstance(sd, (list, tuple)) else sd
        keys = list(state.keys()) if hasattr(state, 'keys') else []
        w_key = next((k for k in keys if k.endswith('causal_knn.correction.0.weight')), None)
        if w_key is not None:
            meta['correction_0_weight_shape'] = list(state[w_key].shape)
            meta['input_dim'] = int(state[w_key].shape[1])
        meta['has_gate_weight'] = any(k.endswith('causal_knn.gate.weight') for k in keys)
    xyz_path = f"{out_dir}/bitstreams/xyz_gpcc.npz"
    if os.path.exists(xyz_path):
        meta['xyz_gpcc_MB'] = os.path.getsize(xyz_path) / 1048576
    reno_path = f"{out_dir}/reno_adapted.pt"
    meta['reno_adapted_exists'] = os.path.exists(reno_path)
    if meta['reno_adapted_exists']:
        meta['reno_adapted_MB'] = os.path.getsize(reno_path) / 1048576
    os.makedirs(LOG_ROOT, exist_ok=True)
    with open(f"{LOG_ROOT}/metadata_gpu{GPU_ID}.jsonl", 'a') as f:
        f.write(json.dumps(meta) + "\n")


def main():
    os.makedirs(LOG_ROOT, exist_ok=True)
    jobs = [(config, lam) for config in JOBS_CONFIGS for lam in LAMBDA_ORDER]
    print(f"=== ABLATION ROME (GPU{GPU_ID}) configs={JOBS_CONFIGS} TOTAL JOBS: {len(jobs)} ===", flush=True)

    timing_rows = []
    for i, (config, lam) in enumerate(jobs, 1):
        out_dir = f"{out_dir_for(config, lam)}"
        done_marker = f"{out_dir}/quant_eval_int8_noacn.json"
        if os.path.exists(done_marker):
            print(f"[{i}/{len(jobs)}] {config} lambda={lam} already done, skipping", flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)
        print(f"[{i}/{len(jobs)}] TRAIN {config} lambda={lam}", flush=True)
        max_attempts = 5
        log_path = f"{out_dir}/training.log"
        for attempt in range(1, max_attempts + 1):
            rc, train_min, killed_for_nan = run_train_with_nan_bailout(
                train_cmd(config, lam, out_dir), log_path)
            if killed_for_nan or (rc == 0 and training_log_ended_in_nan(log_path)):
                nan_event = dict(config=config, lam=lam, attempt=attempt, out_dir=out_dir,
                                  killed_early=killed_for_nan)
                print(f"[{i}/{len(jobs)}] TRAIN attempt {attempt} ended in persistent NaN loss "
                      f"(non-deterministic -- isolated reruns of this exact command/seed trained "
                      f"cleanly) -- retrying same command/seed", flush=True)
                os.makedirs(LOG_ROOT, exist_ok=True)
                with open(f"{LOG_ROOT}/nan_retries_gpu{GPU_ID}.jsonl", 'a') as f:
                    f.write(json.dumps(nan_event) + "\n")
                if attempt < max_attempts:
                    bak = f"{log_path}.nan_attempt{attempt}"
                    if os.path.exists(log_path):
                        os.rename(log_path, bak)
                    continue
                else:
                    rc = 1  # exhausted retries, treat as failed
            break
        if rc != 0:
            print(f"[{i}/{len(jobs)}] TRAIN FAILED (rc={rc}), see {out_dir}/training.log -- continuing", flush=True)
            continue
        eval_min_total = 0.0
        if config == "ON":
            for variant in ["fp32", "int8"]:
                rc_e, em = run(eval_cmd_full(config, lam, out_dir, variant, noacn=False))
                eval_min_total += em
                rc_e, em = run(eval_cmd_full(config, lam, out_dir, variant, noacn=True))
                eval_min_total += em
        else:
            rc_e, em = run(eval_cmd_noacn_int8(config, lam, out_dir))
            eval_min_total += em
        try:
            record_metadata(config, lam, out_dir)
        except Exception as e:
            print(f"[{i}/{len(jobs)}] metadata recording failed: {e}", flush=True)
        timing_rows.append(dict(config=config, lam=lam, train_min=round(train_min, 2),
                                 eval_min=round(eval_min_total, 2)))
        with open(f"{LOG_ROOT}/timing_gpu{GPU_ID}.jsonl", 'a') as f:
            f.write(json.dumps(timing_rows[-1]) + "\n")

    print(f"=== ABLATION ROME (GPU{GPU_ID}) ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
