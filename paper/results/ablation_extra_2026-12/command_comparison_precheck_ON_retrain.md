# 事前チェック: 新しい ON と levelgate_OFF の学習コマンド比較（λ=0.003）

garden・lego の ON を、OFF 構成と同じ手順（`run_ablation_extra_2026-12.py` /
`run_ablation_extra3_2026-12.py` の `train_cmd()` / `eval_cmd_noacn_int8()`）で
5λ全点学習し直す依頼の、開始前の確認。差分が無効化フラグ（なし＝ON）と
出力先（`-m`）だけであることを確認する。

コミット: `f4f0caf`（実験開始直前時点のHEAD。コード自体は依頼2・依頼5・前回の
5-config アブレーションと同一、変更分は `paper/results/` 配下のみ）。

新しい ON の出力先: `outputs/experiments/ablation_extra_2026-12/<dataset>/<scene>/ON/lambda_<λ>`
（既存の levelgate_OFF 等と兄弟ディレクトリ。`carl_full_mid3_4scenes` や
`carl_retrain_bungee_mip360_2026-12` の古い ON とは別物）。

## mipnerf360/garden

**ON**（新規、今回のアブレーション）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/mipnerf360/garden --eval --lod 0 --voxel_size 0.001 --update_init_factor 16 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/mipnerf360/garden/ON/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.0015 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0
```

**levelgate_OFF**（既存、比較用）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/mipnerf360/garden --eval --lod 0 --voxel_size 0.001 --update_init_factor 16 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/mipnerf360/garden/levelgate_OFF/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.0015 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0 --no_use_level_gate
```

差分: `-m`（出力先）と `--no_use_level_gate` の付与のみ。他の引数（voxel_size, lod,
update_init_factor, mask_lr_final, seed, causal_knn_K/hidden_mult, mlp_grid_hidden_mult,
anchor_rate_weight）はすべて同一。 → OK

## nerf_synthetic/lego

**ON**（新規、今回のアブレーション）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/nerf_synthetic/lego --eval --lod 0 --voxel_size 0.001 --update_init_factor 4 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/nerf_synthetic/lego/ON/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.00024 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0
```

**levelgate_OFF**（既存、比較用）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/nerf_synthetic/lego --eval --lod 0 --voxel_size 0.001 --update_init_factor 4 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/nerf_synthetic/lego/levelgate_OFF/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.00024 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0 --no_use_level_gate
```

差分: `-m`（出力先）と `--no_use_level_gate` の付与のみ。他は同一。 → OK

## 既知の制約・補足

- 評価は OFF 構成と同じ `eval_cmd_noacn_int8()`（INT8 / AnchorCondNorm 除外）のみを使う。
  rome の ON で行っていた fp32/int8 × noacn 4variant 評価（`eval_cmd_full`）は行わない。
  依頼本文の「OFF 構成を学習したスクリプトの `eval_cmd_noacn_int8()` を使い」という
  指示に従ったもの。
- 学習は5λ（0.001, 0.002, 0.003, 0.004, 0.005）× 2シーン = 10ジョブのみ。他のシーン・
  構成は学習しない。
- `on_vs_hacpp_official_3scenes.json`（新ONのHAC++公式比BD-Rate）は、rome分も含めて
  このリポジトリのどこにも見当たらなかった。garden/legoの公式HAC++データは
  `hacpp_official/results/{MipNeRF360,SyntheticNeRF}/{garden,lego}.csv` に2点
  （highrate/lowrate）のみで、5λの同一パイプライン計測ではない。この項目は
  ユーザーに別途確認中。
