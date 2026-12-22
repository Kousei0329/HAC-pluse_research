#!/bin/bash
# Reference-method timing (Table 7), same protocol as measure_codec_timing.py. Run sequentially on one GPU.
set -u
cd /workspace/HAC-plus/paper
S=scripts/measure_codec_timing_ref.py; O=results/codec_timing_2026-12/ref
CAT=/opt/conda/envs/cat3dgs_env/bin/python; CGS=/opt/conda/envs/compgs_env/bin/python
run() { echo "=== $(date +%T) $3"; "$1" $S --repo $2 --model_path "$4" --out_json $O/$3.json > $O/$3.log 2>&1; tail -9 $O/$3.log | tr '\n' ' '; echo; }
run $CAT cat3dgs   cat3dgs_tandt_truck_0.002   /workspace/CAT-3DGS/output_log/tnt/truck/0.002
run $CGS compgs    compgs_tandt_truck_0.001    "$(ls -d /workspace/CompGS/outputs/tandt/truck_lambda0.001/*/)"
run $CAT contextgs contextgs_tandt_train_0.001 /workspace/ContextGS/outputs/tandt/train_lambda0.001
run $CAT contextgs contextgs_db_drjohnson_0.001 /workspace/ContextGS/outputs/db/drjohnson_lambda0.001
run $CAT contextgs contextgs_db_playroom_0.001  /workspace/ContextGS/outputs/db/playroom_lambda0.001
run $CAT cat3dgs   cat3dgs_tandt_train_0.002   /workspace/CAT-3DGS/output_log/tnt/train/0.002
run $CAT cat3dgs   cat3dgs_db_drjohnson_0.002  /workspace/CAT-3DGS/output_log/db/drjohnson/0.002
run $CAT cat3dgs   cat3dgs_db_playroom_0.002   /workspace/CAT-3DGS/output_log/db/playroom/0.002
run $CGS compgs    compgs_tandt_train_0.001    "$(ls -d /workspace/CompGS/outputs/tandt/train_lambda0.001/*/)"
run $CGS compgs    compgs_db_drjohnson_0.001   "$(ls -d /workspace/CompGS/outputs/db/drjohnson_lambda0.001/*/)"
run $CGS compgs    compgs_db_playroom_0.001    "$(ls -d /workspace/CompGS/outputs/db/playroom_lambda0.001/*/)"
echo "=== done $(date +%T)"
