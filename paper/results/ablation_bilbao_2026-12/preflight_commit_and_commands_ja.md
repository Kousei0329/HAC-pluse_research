# bilbao アブレーション: 事前確認（コミット・学習/評価コマンド比較）

## 対象タスク
BungeeNeRF/bilbao で、rome と同じ6構成（ON, causal_knn_OFF, anchor_cond_norm_OFF,
context_OFF, levelgate_OFF, reno_OFF）× 5λ（0.001〜0.005）= 30ジョブを学習・評価する。

**rome との最大の違い**: rome の ON は依頼2（`carl_retrain_bungee_mip360_2026-12`）の
既存チェックポイントを再利用していたが、bilbao は ON も含めて6構成すべてを
`run_ablation_bilbao_2026-12.py` で新規に（同一スクリプト・同一手順で）学習する。
既存の他の ON ディレクトリは一切参照しない。

## コミットの確認
今回の学習開始時点のHEAD: `f4f0caf`
（`Complete 5-config ablation (garden+lego, 50 jobs): add context_OFF/anchor_cond_norm_OFF/reno_OFF`）

rome アブレーション開始時点のHEAD: `7a3fce6`

`git diff --stat 7a3fce6..f4f0caf -- train.py eval_quant_variant.py scene/ arguments/ utils/`:
```
eval_quant_variant.py | 9 +++++++++
1 file changed, 9 insertions(+)
```
`train.py`・`scene/`・`arguments/`・`utils/` に差分なし。`eval_quant_variant.py` に
**BungeeNeRF特有のバグ修正**が1件追加されている:

```python
# BungeeNeRF passes --voxel_size 0.0 at train time (CLI sentinel resolved inside
# create_from_pcd, which only runs on from-scratch training); loading via load_iteration here
# never recomputes it, so dataset.voxel_size stays 0.0 and conduct_encoding's anchor/voxel_size
# division produces NaN. Recover the real value from the already-encoded xyz_gpcc.npz instead
# (written by train.py's own run_codec pass at iteration 30000, so it already exists here).
xyz_npz_path = os.path.join(x_bound_path, "xyz_gpcc.npz")
if os.path.exists(xyz_npz_path):
    import numpy as np
    gaussians.voxel_size = float(np.load(xyz_npz_path, allow_pickle=True)["voxel_size"])
```

これはBungeeNeRFシーン（voxel_size=0.0のセンチネル）の評価時に必要な修正であり、
bilbaoの評価はこの修正込みのコードで行われる（rome評価時点でこの修正が入っていたかは
未確認だが、今回のbilbaoでは確実に適用される）。これ以外の学習・評価コードは
rome アブレーション実行時から完全に同一。

## ON と causal_knn_OFF の学習コマンド比較（λ=0.003、実際に `train_cmd()` を呼び出して生成）

### ON
```
ROME  : ... -s /workspace/data/bungeenerf/rome ... -m outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_0.003 ...
BILBAO: ... -s /workspace/data/bungeenerf/bilbao ... -m outputs/experiments/ablation_bilbao_2026-12/ON/lambda_0.003 ...
```
(rome側はこのコマンドを実際には実行しておらず、依頼2の出力を再利用した経緯があるが、
`run_ablation_rome.py`の`train_cmd("ON", ...)`は上記の通り生成される。bilbaoはこれと
完全に同一パラメータで実際に学習する。)

### causal_knn_OFF
```
ROME  : ... -s /workspace/data/bungeenerf/rome ... -m outputs/experiments/ablation_rome_2026-12/causal_knn_OFF/lambda_0.003 ...
BILBAO: ... -s /workspace/data/bungeenerf/bilbao ... -m outputs/experiments/ablation_bilbao_2026-12/causal_knn_OFF/lambda_0.003 ...
```

**両構成とも、差分は `-s`（データセットパス）と `-m`／`--out_json`（出力先）のみ**。
`--lod 30 --voxel_size 0.0 --update_init_factor 128 --mask_lr_final <λ依存式>
--seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4
--anchor_rate_weight 1.0` とアブレーションフラグは完全一致。評価コマンド
（`eval_cmd_noacn_int8`: `--exclude_anchor_cond_norm_size`, `--variant int8`）も同様に
`-s`/`-m`/`--out_json` 以外は完全一致することを確認した。

## run_ablation_bilbao_2026-12.py の rome 版からの変更点（3点 + ON統合）
1. `DATA_PATH`: `bungeenerf/rome` → `bungeenerf/bilbao`
2. 出力先: `ON_OUT_ROOT`（既存ON再利用）を廃止し、`ABLATION_OUT_ROOT =
   outputs/experiments/ablation_bilbao_2026-12` に統一。全構成（ONも含む）が
   `{ABLATION_OUT_ROOT}/{config}/lambda_{lam}` に出力される。
3. ログ保存先: `paper/results/ablation_rome_2026-12` → `paper/results/ablation_bilbao_2026-12`
4. 評価: rome版はONのみ fp32/int8 × noacn/通常の4variant評価（`eval_cmd_full`）を
   行っていたが、依頼文の「評価（eval_cmd_noacn_int8、INT8、ACN除外）が対象」という
   指定に従い、bilbaoでは**ONも含め全構成を`eval_cmd_noacn_int8`の1本に統一**した
   （`eval_cmd_full`は未使用）。これにより学習・評価とも6構成が完全に同一手順になる。

他のハイパーパラメータ（lod, voxel_size, update_init_factor, mask_lr_final, seed,
causal_knn_K, causal_knn_hidden_mult, mlp_grid_hidden_mult, anchor_rate_weight,
NaN再試行の仕組み）はrome版から一切変更していない。

## 実行計画（GPU0/GPU1並列、config単位で分割、λ単位では分割しない）
過去のガーデン実験で、λ単位分割＋独立起動の組み合わせがdone_marker競合（二重学習）を
引き起こした教訓から、今回は**config単位でGPUを完全分離**する（同じconfigを2つの
プロセスが同時に触ることはない）。rome・garden の実測学習時間から概算した重み付けで
以下のように分割する:

- GPU0: `ON, levelgate_OFF, causal_knn_OFF` （ON/levelgate共に重い約170分、causal_knn_OFFは軽い約80分）
- GPU1: `anchor_cond_norm_OFF, reno_OFF, context_OFF` （anchor_cond_norm/reno共に重い約170〜200分、context_OFFは軽い約80分）

概算合計: 各GPUともおよそ(170+170+80)×5λ ≈ 2100分（35時間前後）で、ほぼ均等。
reno_OFFの正確な所要時間はrome側に実測値がないため、garden(mip360)での実測
（reno_OFF ≈ ON と同等の重さ）から類推した概算。
