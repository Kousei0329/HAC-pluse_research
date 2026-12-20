CARL-GS qualitative test-view renders: Deep Blending / drjohnson, lambda=0.001 (highest-quality anchor)

Source checkpoint:
  outputs/experiments/carl_full_mid3_4scenes/db/drjohnson/lambda_0.001
Commit used: b53ddf62a527274bc98c715724e4041dc7d44bb2

Re-rendered: YES.
The checkpoint already had renders/gt PNGs under test/ours_30000/, but those were from
train.py's own end-of-training test-camera pass on the FP32, undecoded, in-memory model
(mean PSNR 29.7175, matching this checkpoint's existing per_view.json exactly, verified by
recomputing pixel-space PSNR from those saved PNGs). That does NOT match the officially
reported number for this checkpoint (29.776291644934453, from quant_eval_int8_noacn.json,
i.e. int8-quantized MLPs, AnchorCondNorm size excluded, decoded_version=True using the
bitstreams/x_bound_min.pkl / x_bound_max.pkl bounds). Since the paper's quantitative numbers
for this checkpoint are the decoded-int8 ones, the renders here were regenerated with that
exact pipeline (one-off script run_retrain... no -- see render_db_high_qualitative.py in the
repo root) instead of reusing the stale FP32 training-time images.

PSNR verification:
  New render mean PSNR (this directory's images): 29.776291644934453
  quant_eval_int8_noacn.json psnr (official reported number): 29.776291644934453
  Difference: 0.0 dB (exact match -- these images were produced by literally the same
  decode+quantize+render code path as that json, just with per-view saving added).
  n_test_cameras: 33

Files:
  renders/00000.png ... 00032.png  -- model's rendered output (decoded int8, ACN excluded)
  gt/00000.png ... 00032.png       -- ground truth test images, same camera order
  per_view.json                   -- per-view PSNR for the images in this directory (this run)
  per_view_original_fp32_trainingtime.json
                                   -- the checkpoint's original per_view.json (FP32,
                                      undecoded, train.py's own end-of-training eval; kept
                                      for reference, does NOT correspond to the PNGs here)
