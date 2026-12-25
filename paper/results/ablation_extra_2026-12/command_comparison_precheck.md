# 事前チェック: ON と levelgate_OFF の学習コマンド比較（λ=0.003）

開始前の確認。差分が無効化フラグと出力先（`-m`）だけであることを確認する。

コミット: `c841fc4` (実験開始直前に `git pull --ff-only` で同期。コード自体は依頼2・依頼5と同一、
変更分は `paper/ieee_access_draft_ja.tex` と `paper/results/` 配下のみ)。

ON の `causal_knn.correction.0.weight` 入力次元・gate有無の確認結果（距離ゲートのある現行版かの確認）:
- garden (mipnerf360) λ=0.003: input_dim=194, has_gate_weight=True → OK
- lego (nerf_synthetic) λ=0.003: input_dim=194, has_gate_weight=True → OK

## mipnerf360/garden

**ON**（既存、`carl_retrain_bungee_mip360_2026-12`。依頼2のバッチで学習済み・λ=0.003のみ完了）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/mipnerf360/garden --eval --lod 0 --voxel_size 0.001 --update_init_factor 16 --iterations 30000 -m outputs/experiments/carl_retrain_bungee_mip360_2026-12/mipnerf360/garden/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.0015 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0
```

**levelgate_OFF**（新規、今回のアブレーション）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/mipnerf360/garden --eval --lod 0 --voxel_size 0.001 --update_init_factor 16 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/mipnerf360/garden/levelgate_OFF/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.0015 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0 --no_use_level_gate
```

差分: `-m`（出力先）と `--no_use_level_gate` の付与のみ。他の引数（voxel_size, lod,
update_init_factor, mask_lr_final, seed, causal_knn_K/hidden_mult, mlp_grid_hidden_mult,
anchor_rate_weight）はすべて同一。 → OK

## nerf_synthetic/lego

**ON**（既存、`carl_full_mid3_4scenes`。5λ全点学習・評価済み）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/nerf_synthetic/lego --eval --lod 0 --voxel_size 0.001 --update_init_factor 4 --iterations 30000 -m outputs/experiments/carl_full_mid3_4scenes/nerf_synthetic/lego/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.00024000000000000003 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0
```
(実際の学習ログの `args: Namespace(...)` から確認: voxel_size=0.001, update_init_factor=4, lod=0,
resolution=-1, mask_lr_final=0.08×λ で各λと一致)

**levelgate_OFF**（新規、今回のアブレーション）:
```
CUDA_VISIBLE_DEVICES={GPU} /opt/conda/envs/HAC_env_pytorch2/bin/python train.py -s /workspace/data/nerf_synthetic/lego --eval --lod 0 --voxel_size 0.001 --update_init_factor 4 --iterations 30000 -m outputs/experiments/ablation_extra_2026-12/nerf_synthetic/lego/levelgate_OFF/lambda_0.003 --lmbda 0.003 --mask_lr_final 0.00024000000000000003 --seed 42 --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --anchor_rate_weight 1.0 --no_use_level_gate
```

差分: `-m`（出力先）と `--no_use_level_gate` の付与のみ。他は同一。 → OK

## 既知の制約（ユーザー確認済み）
garden の ON チェックポイントは、直前まで実行していた依頼2のバッチ
（`carl_retrain_bungee_mip360_2026-12`、本アブレーションのため一時停止）がまだ
λ=0.003 しか完了しておらず、λ=0.001, 0.002, 0.004, 0.005 のON（`point_cloud`）は
存在しない。比較対象（基準点）は旧コードの結果を使うとの指示を受け、この制約は
気にせず本アブレーション（levelgate_OFF / causal_knn_OFF の学習・評価）を5λ全点で
進める。garden λ=0.003以外の行では、本レポートのON列はこの制約により空欄または
既存値なしとして扱う。
