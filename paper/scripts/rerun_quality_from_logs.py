"""Re-run the exact measure_codec_timing.py command recorded in each source log, adding
--quality (SSIM/LPIPS on the decoded model), with --repeats 1 and a new output path.

usage: python rerun_quality_from_logs.py --results_dir paper/results --list srcs.txt --out_dir <dir>
  srcs.txt: one JSON path per line, relative to --results_dir (its .log holds the command).
"""
import argparse, os, shlex, subprocess, time

p = argparse.ArgumentParser()
p.add_argument("--results_dir", required=True)
p.add_argument("--list", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--gpu", default=None, help="pin to this GPU index (CUDA_VISIBLE_DEVICES) and only check it for other processes")
p.add_argument("--ignore_busy", action="store_true", help="skip the other-process wait entirely (quality numbers don't depend on exclusivity, only timing does)")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

env = os.environ.copy()
if a.gpu is not None:
    env["CUDA_VISIBLE_DEVICES"] = a.gpu


def gpu_busy():
    if a.ignore_busy:
        return False
    if a.gpu is not None:
        out = subprocess.run(["nvidia-smi", f"--id={a.gpu}", "--query-compute-apps=pid",
                             "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    else:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    return bool(out)


for src in [l.strip() for l in open(a.list) if l.strip()]:
    out = os.path.join(a.out_dir, os.path.basename(src))
    if os.path.exists(out):
        continue
    cmd = shlex.split(open(os.path.join(a.results_dir, src.replace(".json", ".log"))).readline())
    i = cmd.index("--out_json"); cmd[i + 1] = out
    if "--repeats" in cmd:
        cmd[cmd.index("--repeats") + 1] = "1"
    else:
        cmd += ["--repeats", "1"]
    cmd += ["--quality"]
    while gpu_busy():
        print(time.strftime("%F %T"), "GPU in use by another process; waiting", flush=True)
        time.sleep(60)
    print(time.strftime("%F %T"), "RUN", src, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    with open(out.replace(".json", ".log"), "w") as f:
        f.write(" ".join(cmd) + "\n\n" + r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        print("  FAILED (see log)", flush=True)
