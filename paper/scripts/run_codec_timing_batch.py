"""Run measure_codec_timing.py over a job list, one job at a time.

Jobs JSON: list of {"repo": "carl"|"official", "dir": <checkpoint dir, absolute or
relative to --root>, "dataset", "scene", "lam", optional "repo_dir", optional
"old_code": true (use --old_repo_dir), optional "extra": [extra CLI args]}. Missing "repo" means "carl".

Before each job the GPU must be free of other compute processes; if it is not,
the runner waits (polling every 60 s) instead of measuring. Finished jobs (output
JSON exists) are skipped, so the runner can be restarted.

Usage:
  python run_codec_timing_batch.py --jobs J --root R --out_dir O [--repeats 4]
"""
import argparse, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--jobs", required=True)
p.add_argument("--root", default=".")
p.add_argument("--out_dir", required=True)
p.add_argument("--repeats", type=int, default=4)
p.add_argument("--python", default=sys.executable)
p.add_argument("--carl_repo_dir", default=None, help="default repo_dir for CARL-GS jobs")
p.add_argument("--old_repo_dir", default=None,
               help="code before commit f0610df (no distance gate), for jobs with old_code=true")
a = p.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out_dir, exist_ok=True)


def gpu_busy():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return bool(out)


for j in json.load(open(a.jobs)):
    repo = j.get("repo", "carl")
    name = f"{repo}_{j['dataset']}_{j['scene']}_{j['lam']}.json"
    out = os.path.join(a.out_dir, name)
    if os.path.exists(out):
        continue
    while gpu_busy():
        print(time.strftime("%F %T"), "GPU in use by another process; waiting", flush=True)
        time.sleep(60)
    d = j["dir"] if os.path.isabs(j["dir"]) else os.path.abspath(os.path.join(a.root, j["dir"]))
    cmd = [a.python, os.path.join(HERE, "measure_codec_timing.py"), "--repo", repo,
           "--model_path", d, "--out_json", out, "--repeats", str(a.repeats)]
    rd = j.get("repo_dir") or (a.carl_repo_dir if repo == "carl" else None)
    if j.get("old_code"):
        assert a.old_repo_dir, f"{name} needs --old_repo_dir"
        rd = a.old_repo_dir
    if rd:
        cmd += ["--repo_dir", rd]
    cmd += j.get("extra", [])
    print(time.strftime("%F %T"), "RUN", name, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(out.replace(".json", ".log"), "w") as f:
        f.write(" ".join(cmd) + "\n\n" + r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        print("  FAILED (see log)", flush=True)
