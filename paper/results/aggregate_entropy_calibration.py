"""Aggregate entropy_calibration/*.json into a per-dataset table (paired scenes only)."""
import json, glob, os, collections, statistics as st
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entropy_calibration")
R = {}
for f in glob.glob(f"{D}/*.json"):
    b = os.path.basename(f)[:-5]
    repo, name = b.split("_", 1)
    R[(repo, name)] = json.load(open(f))
DS = {"tt": "TT", "db": "DB", "nf": "NeRF Synthetic", "mip": "Mip360", "bg": "Bungee"}
rows = collections.OrderedDict()
out = {}
for pre, dname in DS.items():
    names = sorted({n for (r, n) in R if n.startswith(pre + "_") and ("carl", n) in R and ("official", n) in R})
    agg = {}
    for repo in ("official", "carl"):
        a = {}
        for attr in ("feat", "scaling", "offsets"):
            a[attr] = {k: st.mean(R[(repo, n)][attr][k] for n in names)
                       for k in ("bits_per_element", "z_std", "z_mean", "kl_z_vs_normal_nats", "kl_pit_vs_uniform_nats")}
            a[attr]["hist_pit"] = [st.mean(v) for v in zip(*[R[(repo, n)][attr]["hist_pit"] for n in names])]
            a[attr]["hist_z"] = [st.mean(v) for v in zip(*[R[(repo, n)][attr]["hist_z"] for n in names])]
        a["bits_per_anchor"] = st.mean(R[(repo, n)]["all_attrs"]["bits_per_anchor"] for n in names)
        a["n_anchors"] = st.mean(R[(repo, n)]["n_anchors_coded"] for n in names)
        a["MB_feat_scal_off"] = st.mean(R[(repo, n)]["all_attrs"]["total_MB"] for n in names)
        agg[repo] = a
    out[dname] = dict(scenes=names, **agg)
json.dump(out, open(os.path.join(os.path.dirname(D), "entropy_calibration_summary.json"), "w"), indent=1)
print(f"{'dataset':15s} {'n':>2s} | {'feat bit/el':>17s} | {'scal bit/el':>13s} | {'off bit/el':>13s} | {'bits/anchor':>15s} | {'feat z_std':>11s} | {'KLpit feat':>15s} | {'KLpit scal':>13s}")
for d, v in out.items():
    o, c = v["official"], v["carl"]
    pf = lambda a, k, fmt: f"{o[a][k]:{fmt}}→{c[a][k]:{fmt}}"
    print(f"{d:15s} {len(v['scenes']):2d} | {pf('feat','bits_per_element','.3f')} ({(c['feat']['bits_per_element']/o['feat']['bits_per_element']-1)*100:+.1f}%) | "
          f"{pf('scaling','bits_per_element','.2f')} | {pf('offsets','bits_per_element','.2f')} | "
          f"{o['bits_per_anchor']:.1f}→{c['bits_per_anchor']:.1f} ({(c['bits_per_anchor']/o['bits_per_anchor']-1)*100:+.1f}%) | "
          f"{pf('feat','z_std','.3f')} | {pf('feat','kl_pit_vs_uniform_nats','.4f')} | {pf('scaling','kl_pit_vs_uniform_nats','.3f')}")
