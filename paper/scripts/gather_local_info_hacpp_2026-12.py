"""Summarize measure_local_info_residual / measure_collision_contamination JSONs
for the HAC++ official hash-size ablation on rome (log2=13/15/17, lambda=0.003).
"""
import json
import os

OUTDIR = "paper/results/hash_size_rome_2026-12/hacpp/local_info"
LOG2S = (13, 15, 17)

summary = {}
for l2 in LOG2S:
    li = json.load(open(os.path.join(OUTDIR, f"local_info_residual_log2_{l2}.json")))
    co = json.load(open(os.path.join(OUTDIR, f"collision_contamination_log2_{l2}.json")))

    valid_rows = [r for r in co["levels"] if "feat" in r]
    l11 = next(r for r in co["levels"] if r["level"] == 11)

    def avg(key, field):
        return sum(r[key][field] for r in valid_rows) / len(valid_rows)

    summary[str(l2)] = {
        "n_anchors": li["n_anchors"],
        "local_info_residual": {
            "all_knn": li["all_knn"],
            "by_rank_retained": [round(b["retained"], 4) for b in li["by_rank"]],
        },
        "collision_contamination": {
            "n_levels_valid": len(valid_rows),
            "L11": {
                "res": l11["res"],
                "n_colliding_pairs": l11["n_colliding_pairs"],
                "hash_level_excess": l11["hash_level"]["excess"],
                "feat_excess": l11["feat"]["excess"],
                "pred_mean_excess": l11["pred_mean"]["excess"],
            },
            "all_level_avg": {
                "n_colliding_pairs_mean": sum(r["n_colliding_pairs"] for r in valid_rows) / len(valid_rows),
                "hash_level_excess": avg("hash_level", "excess"),
                "feat_excess": avg("feat", "excess"),
                "pred_mean_excess": avg("pred_mean", "excess"),
            },
        },
    }

out_path = os.path.join(OUTDIR, "summary_local_info_hacpp_2026-12.json")
json.dump(summary, open(out_path, "w"), indent=2)
print(json.dumps(summary, indent=2))
print("saved", out_path)
