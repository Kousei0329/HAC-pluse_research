"""Collect encoding / decoding time and test FPS from training logs (outputs.log).
Values: last 'Encoded time ... Total', last 'Decoded time ... Total', last 'Test FPS'.
Usage: python collect_enc_dec_time.py <label> <dir> [<label> <dir> ...]  (prints JSON)"""
import json, re, sys
out = {}
a = sys.argv[1:]
for label, d in zip(a[0::2], a[1::2]):
    txt = open(f"{d}/outputs.log", errors="ignore").read()
    enc = re.findall(r"Encoded time in s:.*?Total ([0-9.]+)", txt)
    dec = re.findall(r"Decoded time in s:.*?Total ([0-9.]+)", txt)
    fps = re.findall(r"Test FPS: (?:\x1b\[1;35m)?([0-9.]+)", txt)
    size = re.findall(r"Encoded sizes in MB:.*?Total ([0-9.]+)", txt)
    out[label] = dict(dir=d, enc_s=float(enc[-1]), dec_s=float(dec[-1]), fps=float(fps[-1]),
                      log_total_MB=float(size[-1]) if size else None)
print(json.dumps(out, indent=1))
