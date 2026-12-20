CARL-GS qualitative test-view renders: Deep Blending / playroom, lambda=0.001 (highest-quality anchor)

Source checkpoint:
  outputs/experiments/carl_full_mid3_4scenes/db/playroom/lambda_0.001
Commit used: b53ddf62a527274bc98c715724e4041dc7d44bb2

Re-rendered: YES.
Same situation as db_drjohnson_high/ (see that README for the full explanation): the
checkpoint's existing test/ours_30000/ PNGs and per_view.json are from train.py's FP32,
undecoded, in-memory end-of-training evaluation (mean PSNR 30.0922, confirmed by recomputing
pixel-space PSNR from those saved PNGs), not the official decoded-int8 number
(31.030854849979796, from quant_eval_int8_noacn.json). Re-rendered with the decoded-int8,
AnchorCondNorm-excluded pipeline instead (run_retrain... see render_db_high_qualitative.py
in the repo root).

PSNR verification:
  New render mean PSNR (this directory's images): 31.030854849979796
  quant_eval_int8_noacn.json psnr (official reported number): 31.030854849979796
  Difference: 0.0 dB (exact match)
  n_test_cameras: 29

Files:
  renders/00000.png ... 00028.png  -- model's rendered output (decoded int8, ACN excluded)
  gt/00000.png ... 00028.png       -- ground truth test images, same camera order
  per_view.json                   -- per-view PSNR for the images in this directory (this run)
  per_view_original_fp32_trainingtime.json
                                   -- the checkpoint's original per_view.json (FP32,
                                      undecoded, train.py's own end-of-training eval; kept
                                      for reference, does NOT correspond to the PNGs here)
