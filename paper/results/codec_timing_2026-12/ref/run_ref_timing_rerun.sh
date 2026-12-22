#!/bin/bash
# Re-run after fixing the CAT-3DGS loading (decoded_version) and the CompGS per-repeat reload.
set -u
cd /workspace/HAC-plus/paper
S=scripts/measure_codec_timing_ref.py; O=results/codec_timing_2026-12/ref
CAT=/opt/conda/envs/cat3dgs_env/bin/python; CGS=/opt/conda/envs/compgs_env/bin/python
run() { echo "=== $(date +%T) $3"; "$1" $S --repo $2 --model_path "$4" --out_json $O/$3.json > $O/$3.log 2>&1; tail -9 $O/$3.log | tr '\n' ' '; echo; }
run $CGS compgs    compgs_tandt_truck_0.001    "$(ls -d /workspace/CompGS/outputs/tandt/truck_lambda0.001/*/)"
run $CAT cat3dgs   cat3dgs_tandt_truck_0.002   /workspace/CAT-3DGS/output_log/tnt/truck/0.002
run $CAT cat3dgs   cat3dgs_tandt_train_0.002   /workspace/CAT-3DGS/output_log/tnt/train/0.002
run $CAT cat3dgs   cat3dgs_db_drjohnson_0.002  /workspace/CAT-3DGS/output_log/db/drjohnson/0.002
run $CAT cat3dgs   cat3dgs_db_playroom_0.002   /workspace/CAT-3DGS/output_log/db/playroom/0.002
echo "=== done $(date +%T)"
