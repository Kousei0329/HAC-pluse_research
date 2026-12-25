# ablation_extra_2026-12 最終レポート（5機構アブレーション、garden + lego、全30ジョブ完了）

日付: 2026-12-25　コミット: `c841fc49bca6a006d168248b935c289ae12e4f41`
（実験開始前に `git pull --ff-only` で同期。コード自体は変更なし。変更分は本レポートと
`paper/results/ablation_extra_2026-12/`、`paper/scripts/`、`paper/figures/` 配下のみ）

対象: `run_ablation_extra3_2026-12.py` による3機構（`context_OFF` / `anchor_cond_norm_OFF` /
`reno_OFF`）× garden（mipnerf360）/ lego（nerf_synthetic）× 5点の$\lambda$（0.001–0.005）
= 30ジョブのバッチ。既存の2機構（`levelgate_OFF` / `causal_knn_OFF`、`run_ablation_extra_2026-12.py`
で学習済み・20ジョブ）と合わせ、本レポートでは **5機構 × 2シーン × 5λ = 50ジョブ全点**を
まとめて報告する。

---

## 1. 学習コマンドの比較（ON との差分確認）

`run_ablation_extra3_2026-12.py` の `train_cmd()` / `eval_cmd_noacn_int8()` はベースとなる
位置引数・ハイパーパラメータ（`voxel_size`, `lod`, `update_init_factor`, `mask_lr_final`,
`seed=42`, `causal_knn_K=8`, `causal_knn_hidden_mult=2`, `mlp_grid_hidden_mult=4`,
`anchor_rate_weight=1.0`）をONの学習コマンド（`carl_retrain_bungee_mip360_2026-12` /
`carl_full_mid3_4scenes`）と完全に同一の値で構築しており、差分は出力先（`-m`）と
機構無効化フラグの付与のみ（`levelgate_OFF` / `causal_knn_OFF` の2機構については
`command_comparison_precheck.md` で確認済み）。本バッチの3機構のフラグ差分:

| config | 学習時の追加フラグ | 評価時の追加フラグ |
|---|---|---|
| `context_OFF` | `--no_use_causal_knn --no_use_anchor_cond_norm` | 同左（causal_knn + AnchorCondNorm 両方を無効化） |
| `anchor_cond_norm_OFF` | `--no_use_anchor_cond_norm` | 同左 |
| `reno_OFF` | `--no_use_reno --no_train_reno` | `--no_use_reno`（`--no_train_reno` は `train.py` 専用で `eval_quant_variant.py` 未対応のため評価コマンドでは除外。これは既存の `run_ablation_rome.py` の `reno_OFF` 評価コマンドと同じフィルタ処理） |

他の引数はすべて同一であることをソースコード（`run_ablation_extra3_2026-12.py` の
`CONFIGS` dict と `train_cmd`/`eval_cmd_noacn_int8` 関数定義）から直接確認済み。 → OK

garden の ON チェックポイントは `carl_retrain_bungee_mip360_2026-12`（本アブレーションのため
一時停止中）が $\lambda=0.003$ のみ完了しており、他の4点（0.001, 0.002, 0.004, 0.005）は
存在しない（既知の制約、`command_comparison_precheck.md` に記載済み）。garden の BD-Rate は
この制約により計算不能（詳細は §3）。lego の ON は `carl_full_mid3_4scenes` で5点全て完了済み。

---

## 2. scene × config × λ 表（PSNR / SSIM / LPIPS / transmission size / 属性別サイズ）

transmission size は `quant_eval_int8_noacn.json` の `total_size_MB`（推定ビット内訳に基づく
anchor推定値を含む）から、その**推定** anchor 寄与分を差し引き、実際の G-PCC 符号化後の
`bitstreams/xyz_gpcc.npz` の実ファイルサイズに置き換えたもの:

```
transmission_MB = total_size_MB − anchor_estimated_MB + gpcc_actual_MB
```

この定義は既存の `lego_ablation_raw_metrics.json`（ON / `levelgate_OFF` / `causal_knn_OFF`）の
値と小数点以下まで完全一致することを確認済み（`paper/scripts/gather_ablation_extra_metrics.py`
参照）。

(以下の表の "anchor" 列は実測 G-PCC サイズ。feat/scaling/offsets/hash/masks/MLPs は
`estimate_final_bits_log` のビット内訳推定値、MLPs のみ `mlp_size_MB` と同一)

### mipnerf360/garden

| config | λ | PSNR | SSIM | LPIPS | transmission(MB) | anchor(G-PCC実測) | feat | scaling | offsets | hash | masks | MLPs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ON（フルモデル） | 0.003 | 27.24 | 0.8361 | 0.1715 | 12.552 | 0.816 | 6.204 | 2.215 | 2.331 | 0.104 | 0.434 | 0.448 |
| LevelSEGate OFF | 0.001 | 27.49 | 0.8512 | 0.1394 | 21.611 | 1.058 | 11.389 | 3.090 | 4.845 | 0.123 | 0.659 | 0.448 |
| LevelSEGate OFF | 0.002 | 27.44 | 0.8446 | 0.1539 | 15.924 | 1.067 | 8.117 | 2.525 | 3.131 | 0.115 | 0.522 | 0.448 |
| LevelSEGate OFF | 0.003 | 27.21 | 0.8362 | 0.1714 | 12.648 | 0.883 | 6.328 | 2.213 | 2.248 | 0.100 | 0.428 | 0.448 |
| LevelSEGate OFF | 0.004 | 27.12 | 0.8303 | 0.1834 | 10.667 | 0.776 | 5.084 | 1.972 | 1.898 | 0.104 | 0.385 | 0.448 |
| LevelSEGate OFF | 0.005 | 27.00 | 0.8240 | 0.1950 | 9.285 | 0.784 | 4.207 | 1.787 | 1.612 | 0.101 | 0.346 | 0.448 |
| causal_knn OFF | 0.001 | 27.55 | 0.8517 | 0.1389 | 21.633 | 0.993 | 11.411 | 3.099 | 4.970 | 0.113 | 0.668 | 0.379 |
| causal_knn OFF | 0.002 | 27.36 | 0.8434 | 0.1567 | 15.836 | 0.939 | 8.030 | 2.511 | 3.375 | 0.103 | 0.498 | 0.379 |
| causal_knn OFF | 0.003 | 27.17 | 0.8340 | 0.1758 | 13.060 | 0.838 | 6.012 | 2.948 | 2.389 | 0.090 | 0.404 | 0.379 |
| causal_knn OFF | 0.004 | 27.09 | 0.8295 | 0.1850 | 10.527 | 0.818 | 5.002 | 1.964 | 1.890 | 0.096 | 0.379 | 0.379 |
| causal_knn OFF | 0.005 | 26.88 | 0.8203 | 0.2015 | 9.813 | 0.751 | 4.006 | 2.499 | 1.777 | 0.088 | 0.314 | 0.379 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.001 | 27.37 | 0.8511 | 0.1385 | 22.105 | 1.078 | 11.613 | 3.140 | 5.139 | 0.090 | 0.665 | 0.379 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.002 | 27.45 | 0.8441 | 0.1556 | 16.589 | 0.944 | 8.143 | 3.434 | 3.087 | 0.092 | 0.510 | 0.379 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.003 | 27.17 | 0.8351 | 0.1730 | 12.350 | 0.801 | 6.209 | 2.163 | 2.278 | 0.096 | 0.423 | 0.379 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.004 | 27.06 | 0.8284 | 0.1869 | 10.508 | 0.745 | 4.965 | 1.922 | 2.039 | 0.091 | 0.367 | 0.379 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.005 | 27.00 | 0.8240 | 0.1955 | 9.170 | 0.719 | 4.239 | 1.794 | 1.615 | 0.082 | 0.341 | 0.379 |
| AnchorCondNorm OFF | 0.001 | 27.54 | 0.8513 | 0.1392 | 21.630 | 0.984 | 11.325 | 3.062 | 5.045 | 0.105 | 0.662 | 0.448 |
| AnchorCondNorm OFF | 0.002 | 27.46 | 0.8445 | 0.1545 | 15.992 | 0.956 | 8.231 | 2.537 | 3.195 | 0.102 | 0.525 | 0.448 |
| AnchorCondNorm OFF | 0.003 | 27.18 | 0.8347 | 0.1741 | 12.557 | 0.822 | 6.153 | 2.142 | 2.483 | 0.095 | 0.415 | 0.448 |
| AnchorCondNorm OFF | 0.004 | 27.11 | 0.8303 | 0.1829 | 10.773 | 0.819 | 5.089 | 1.973 | 1.951 | 0.105 | 0.389 | 0.448 |
| AnchorCondNorm OFF | 0.005 | 27.02 | 0.8244 | 0.1937 | 9.352 | 0.734 | 4.258 | 1.799 | 1.663 | 0.100 | 0.352 | 0.448 |
| RENO OFF (G-PCC) | 0.001 | 27.57 | 0.8514 | 0.1389 | 22.075 | 1.179 | 11.220 | 3.048 | 5.404 | 0.114 | 0.662 | 0.448 |
| RENO OFF (G-PCC) | 0.002 | 27.39 | 0.8447 | 0.1529 | 16.223 | 1.088 | 8.223 | 2.589 | 3.227 | 0.112 | 0.537 | 0.448 |
| RENO OFF (G-PCC) | 0.003 | 27.26 | 0.8362 | 0.1717 | 12.854 | 0.913 | 6.202 | 2.193 | 2.573 | 0.098 | 0.429 | 0.448 |
| RENO OFF (G-PCC) | 0.004 | 27.15 | 0.8315 | 0.1804 | 11.095 | 0.895 | 5.188 | 2.045 | 2.014 | 0.103 | 0.403 | 0.448 |
| RENO OFF (G-PCC) | 0.005 | 27.01 | 0.8250 | 0.1923 | 9.498 | 0.846 | 4.217 | 1.841 | 1.693 | 0.097 | 0.358 | 0.448 |

### nerf_synthetic/lego

| config | λ | PSNR | SSIM | LPIPS | transmission(MB) | anchor(G-PCC実測) | feat | scaling | offsets | hash | masks | MLPs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ON（フルモデル） | 0.001 | 35.88 | 0.9813 | 0.0185 | 1.309 | 0.052 | 0.495 | 0.183 | 0.246 | 0.041 | 0.046 | 0.246 |
| ON（フルモデル） | 0.002 | 35.20 | 0.9787 | 0.0226 | 1.004 | 0.048 | 0.299 | 0.194 | 0.152 | 0.030 | 0.034 | 0.246 |
| ON（フルモデル） | 0.003 | 34.62 | 0.9762 | 0.0269 | 0.778 | 0.045 | 0.211 | 0.103 | 0.116 | 0.027 | 0.029 | 0.246 |
| ON（フルモデル） | 0.004 | 33.93 | 0.9727 | 0.0329 | 0.715 | 0.037 | 0.142 | 0.163 | 0.080 | 0.024 | 0.022 | 0.246 |
| ON（フルモデル） | 0.005 | 33.36 | 0.9693 | 0.0390 | 0.627 | 0.033 | 0.114 | 0.127 | 0.071 | 0.017 | 0.019 | 0.246 |
| LevelSEGate OFF | 0.001 | 35.85 | 0.9813 | 0.0183 | 1.306 | 0.054 | 0.509 | 0.159 | 0.254 | 0.036 | 0.046 | 0.246 |
| LevelSEGate OFF | 0.002 | 35.20 | 0.9789 | 0.0222 | 0.968 | 0.052 | 0.310 | 0.130 | 0.160 | 0.033 | 0.035 | 0.246 |
| LevelSEGate OFF | 0.003 | 34.64 | 0.9764 | 0.0263 | 0.863 | 0.046 | 0.220 | 0.183 | 0.111 | 0.028 | 0.029 | 0.246 |
| LevelSEGate OFF | 0.004 | 34.07 | 0.9736 | 0.0309 | 0.681 | 0.042 | 0.159 | 0.092 | 0.089 | 0.027 | 0.025 | 0.246 |
| LevelSEGate OFF | 0.005 | 33.53 | 0.9705 | 0.0365 | 0.601 | 0.037 | 0.119 | 0.086 | 0.069 | 0.024 | 0.021 | 0.246 |
| causal_knn OFF | 0.001 | 35.79 | 0.9810 | 0.0189 | 1.365 | 0.051 | 0.502 | 0.250 | 0.310 | 0.032 | 0.042 | 0.178 |
| causal_knn OFF | 0.002 | 34.90 | 0.9774 | 0.0250 | 0.965 | 0.044 | 0.286 | 0.189 | 0.221 | 0.020 | 0.028 | 0.178 |
| causal_knn OFF | 0.003 | 34.30 | 0.9744 | 0.0306 | 0.765 | 0.038 | 0.192 | 0.191 | 0.126 | 0.018 | 0.023 | 0.178 |
| causal_knn OFF | 0.004 | 33.40 | 0.9694 | 0.0397 | 0.610 | 0.031 | 0.129 | 0.134 | 0.101 | 0.019 | 0.017 | 0.178 |
| causal_knn OFF | 0.005 | 32.77 | 0.9651 | 0.0468 | 0.481 | 0.028 | 0.102 | 0.074 | 0.066 | 0.017 | 0.015 | 0.178 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.001 | 35.84 | 0.9812 | 0.0187 | 1.248 | 0.051 | 0.544 | 0.161 | 0.242 | 0.028 | 0.043 | 0.178 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.002 | 34.95 | 0.9776 | 0.0246 | 1.051 | 0.043 | 0.377 | 0.201 | 0.209 | 0.014 | 0.029 | 0.178 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.003 | 34.39 | 0.9750 | 0.0291 | 0.832 | 0.039 | 0.274 | 0.169 | 0.131 | 0.016 | 0.025 | 0.178 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.004 | 33.93 | 0.9726 | 0.0334 | 0.705 | 0.038 | 0.222 | 0.156 | 0.080 | 0.008 | 0.022 | 0.178 |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | 0.005 | 33.41 | 0.9695 | 0.0388 | 0.519 | 0.033 | 0.139 | 0.080 | 0.062 | 0.007 | 0.019 | 0.178 |
| AnchorCondNorm OFF | 0.001 | 35.79 | 0.9811 | 0.0191 | 1.359 | 0.053 | 0.552 | 0.168 | 0.267 | 0.030 | 0.043 | 0.246 |
| AnchorCondNorm OFF | 0.002 | 35.18 | 0.9787 | 0.0226 | 0.985 | 0.047 | 0.339 | 0.141 | 0.153 | 0.024 | 0.035 | 0.246 |
| AnchorCondNorm OFF | 0.003 | 34.57 | 0.9759 | 0.0270 | 0.828 | 0.041 | 0.235 | 0.144 | 0.111 | 0.022 | 0.029 | 0.246 |
| AnchorCondNorm OFF | 0.004 | 33.87 | 0.9724 | 0.0337 | 0.687 | 0.046 | 0.171 | 0.086 | 0.097 | 0.018 | 0.022 | 0.246 |
| AnchorCondNorm OFF | 0.005 | 33.31 | 0.9689 | 0.0397 | 0.603 | 0.033 | 0.131 | 0.092 | 0.067 | 0.015 | 0.018 | 0.246 |
| RENO OFF (G-PCC) | 0.001 | 35.77 | 0.9810 | 0.0191 | 1.337 | 0.069 | 0.505 | 0.172 | 0.264 | 0.037 | 0.043 | 0.246 |
| RENO OFF (G-PCC) | 0.002 | 35.17 | 0.9787 | 0.0226 | 0.975 | 0.065 | 0.312 | 0.128 | 0.157 | 0.031 | 0.036 | 0.246 |
| RENO OFF (G-PCC) | 0.003 | 34.48 | 0.9755 | 0.0281 | 0.809 | 0.057 | 0.210 | 0.102 | 0.142 | 0.025 | 0.027 | 0.246 |
| RENO OFF (G-PCC) | 0.004 | 33.85 | 0.9721 | 0.0342 | 0.714 | 0.047 | 0.141 | 0.138 | 0.099 | 0.021 | 0.021 | 0.246 |
| RENO OFF (G-PCC) | 0.005 | 33.41 | 0.9695 | 0.0387 | 0.650 | 0.046 | 0.111 | 0.131 | 0.075 | 0.021 | 0.019 | 0.246 |

生データ: `garden_ablation_raw_metrics.json` / `lego_ablation_raw_metrics.json`

---

## 3. BD-Rate（vs ON、transmission size基準）

`paper/results/compute_bd_rate_carlgs_vs_all.py` の `pareto`/`strict`/`bd_rate` 関数
（PCHIP補間、Pareto-optimal点のみ使用）をそのまま流用（`paper/scripts/gather_ablation_extra_metrics.py`）。
符号は **正 = ONより多くのビットが必要（その機構を切ると圧縮効率が悪化）**、
**負 = ONより少ないビットで済む（その機構を切った方が圧縮効率が良い＝機構がむしろ有害）**。

### lego（5点ON、BD-Rate計算可能）

| config | BD-Rate vs ON | PSNR重複区間 |
|---|---|---|
| LevelSEGate OFF | **-1.58%** | 2.318 dB |
| causal_knn OFF | +4.29% | 2.426 dB |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | **+5.16%** | 2.432 dB |
| AnchorCondNorm OFF | +1.11% | 2.430 dB |
| RENO OFF (G-PCC) | +2.46% | 2.361 dB |

LevelSEGate OFF のみ負（lego上ではLevelSEGateがむしろ圧縮効率を下げている）。他の4機構は
いずれも正で、ON（フルモデル）の圧縮効率の方が高い＝各機構はlego上で素直に効いている。
`context_OFF`（causal_knn + AnchorCondNorm 同時OFF）が最大の+5.16%で、単体OFF
（causal_knn: +4.29%, AnchorCondNorm: +1.11%）の和に近い（やや劣加法的）。

### garden（**ON が λ=0.003 の1点のみ → BD-Rate計算不能**）

`bd_rate()` はPareto-optimal点を2点以上要求するため、ON側が1点のみの garden では
全5機構で `None` を返す（`garden_bd_rate_vs_ON.json` に記録）。代替として、
**唯一ONと重なる λ=0.003 1点でのtransmission sizeの相対差**を示す:

| config | λ=0.003 size差（vs ON, 12.552MB） | λ=0.003 PSNR差 |
|---|---|---|
| LevelSEGate OFF | +0.76% | -0.03 dB |
| causal_knn OFF | +4.05% | -0.07 dB |
| causal_knn + AnchorCondNorm OFF (`context_OFF`) | **-1.61%** | -0.07 dB |
| AnchorCondNorm OFF | +0.04% | -0.06 dB |
| RENO OFF (G-PCC) | +2.41% | +0.02 dB |

garden では `context_OFF` が唯一「ONよりサイズが小さい」(-1.61%) 点であり、lego の
+5.16%（ONより悪化）と**符号が逆転**している（§5で詳述）。ただし garden は単一λ点の
比較であり、BD-Rateのような曲線全体の評価ではない点に注意。

---

## 4. NaN再試行・学習時間サマリ（全restartサイクル・両GPU合算）

`timing_gpu{0,1}.jsonl`（計50エントリ=5 config×2シーン×5λ、全て成功時のみ記録）と
`nan_retries_gpu{0,1}.jsonl`（計59エントリ=全NaN killイベント、両GPUのログファイルは
`run_ablation_extra_2026-12.py`（2config）と `run_ablation_extra3_2026-12.py`（3config）で
共有されているため、5config分すべてを含む）を集計。

- **総学習時間**: 4709.4分（約78.5時間）、総評価時間: 32.6分（50ジョブ合計）
- **シーン別平均学習時間**: garden 157.6分/job、lego 30.7分/job（garden は lego の約5倍）
- **NaN kill総数**: 59件（garden 49件 / lego 10件 = garden が全体の83%を占める）
- **NaN killが1回以上発生したジョブ**: 20/50（40%）。残り30/50（60%）は無事故で一発成功
- **NaN kill回数の多いジョブ上位**（全restartサイクル合算）:

| scene/config/λ | NaN kill回数 | 備考 |
|---|---|---|
| garden/anchor_cond_norm_OFF/0.003 | 9 | 同一restartサイクル内で収束（5回上限内） |
| garden/reno_OFF/0.001 | 9 | 同左 |
| garden/reno_OFF/0.004 | 6 | **5回上限を使い切り、オーケストレータを手動で再起動（新プロセス）、2サイクル目のattempt 2で成功**（195.8分） |
| garden/context_OFF/0.001 | 5 | 同一サイクル内 attempt 6で成功 |
| garden/context_OFF/0.005 | 5 | 同左 |
| garden/reno_OFF/0.002 | 4 | attempt 5で成功、99.7%地点（29900/30000）まで2280億規模のlossスパイクを乗り越えた後に成功（本バッチ中もっとも際どいケース、208.2分） |
| garden/reno_OFF/0.003 | 3 | - |
| garden/context_OFF/0.002 | 3 | - |
| lego/causal_knn_OFF/0.004 | 2 | lego側の数少ない非NaN安定の例外 |
| lego/context_OFF/0.003 | 2 | 同上 |
| lego/anchor_cond_norm_OFF/0.002 | 2 | 同上（attempt 3で成功） |

残りのジョブ（garden 4件・lego 4件）はいずれも1回のみのNaN killで次attemptで成功。

**garden/reno_OFF/0.004 は本バッチ唯一、単一オーケストレータプロセスの5回attempt上限を
使い切り、新しいオーケストレータプロセス（GPU_ID=1 で再起動）による2サイクル目で
ようやく成功したジョブ**。1サイクル目は5回とも iter=1500 でNaN killされ `TRAIN FAILED (rc=1)`
でプロセス終了（`ALL DONE` 出力）。再起動後の2サイクル目はattempt 1がNaN kill、attempt 2が
583M・12800・9.7億・77.5・98771.85・3.5億・6.07の7回の有限値lossスパイク（いずれも非NaN）を
乗り越えて195.8分で成功。

---

## 5. 非単調な点とその仮説

### (a) スケール依存のLevelSEGate寄与（既出の知見、本バッチで再確認）
`rome`（BungeeNeRF、request 7既出）: LevelSEGate OFF で **+46.1%**（LevelSEGateが強く効く）。
`lego`（本バッチ）: LevelSEGate OFF で **-1.58%**（LevelSEGateがむしろ有害）。
シーン規模・階層構造の複雑さに応じてLevelSEGateの寄与が逆転することが、rome/lego の
対比で明確になった。

### (b) garden特有の極端なNaN脆弱性 vs legoのほぼ完全な安定性
本バッチのNaN kill 59件のうち49件（83%）がgardenに集中し、legoは10件（17%）のみ。
garden（mipnerf360、実シーン・24台のテストカメラ、学習平均157.6分/job）は、lego
（nerf_synthetic、合成シーン・200台のテストカメラ、学習平均30.7分/job）よりはるかに
大規模かつ訓練時間が長く、その分だけ訓練序盤（iter≈1500–1900付近）での数値不安定性に
晒される機会が多いと考えられる。legoでは唯一 `anchor_cond_norm_OFF/λ=0.002` が2回NaN
killされた（attempt 3で成功）が、これはlegoにおける数少ない例外であり、残りのlego
ジョブはほぼ一発成功または1回のkillのみで安定していた。NaN脆弱性の序列は
**garden ≫ rome > lego** と見られる（garden・rome は実シーン/大規模シーン、lego は
合成シーン・小規模という共通点がある）。

### (c)「5回attempt失敗=恒久的失敗」ではなく「そのrestartサイクルでの試行回数不足」
本バッチ全体を通じて確認された重要な知見: **同一オーケストレータプロセス内で5回の
NaN再試行上限を使い切って失敗したジョブは、いずれも新しいオーケストレータプロセスでの
再起動（2サイクル目）、または同一サイクル内のより後のattemptで最終的に成功しており、
恒久的に失敗したジョブは本バッチ30ジョブ中ゼロ**。具体的には:
- `context_OFF/λ=0.002`（attempt 4で成功）
- `reno_OFF/λ=0.001`（attempt 5で成功、214.1分）
- `context_OFF/λ=0.005`（同一サイクル内で成功）
- `reno_OFF/λ=0.002`（attempt 5で成功、208.2分。99.7%地点で2280億規模のlossスパイクを
  乗り越えた、本バッチ最大の際どいケース）
- `context_OFF/λ=0.004`（attempt 2で成功）
- `reno_OFF/λ=0.004`（**唯一、1サイクル目の5回attemptをすべて使い切ってプロセスが
  `ALL DONE`で終了し、オーケストレータの手動再起動が必要だった**ジョブ。2サイクル目の
  attempt 2で成功、195.8分）

これを含め、ガーデン・lego を合わせた既出の2機構分（`levelgate_OFF`/`causal_knn_OFF`、
計20ジョブ）と本バッチの3機構分（計30ジョブ）を合算した**50ジョブ全点が、すべての
restartサイクル・GPU分担を数え終えた時点で最終的に成功しており、恒久的な失敗ジョブは
1件も存在しない**。NaN再試行機構（15秒ごとのポーリング、iter≥1500かつ直近10イテレーション
のLossがすべて文字列`'nan'`の場合にSIGKILLでプロセスグループを終了、同一コマンド・シードで
最大5回まで再試行）は、有限値の巨大なlossスパイク（観測された最大値は2280億）では一切
反応せず、文字列`'nan'`のみを検知対象とする設計のため、巨大だが有限な値からの自然回復を
妨げない。これが、garden側の極端なNaN頻発にもかかわらず最終的に全ジョブが収束した
実質的な理由と考えられる。

### (d) `context_OFF` のscene依存の符号反転
lego上の `context_OFF`（causal_knn + AnchorCondNorm 同時OFF）はBD-Rate **+5.16%**
（ONより悪化、5機構中最大の悪化幅）。一方garden上では、唯一ONと重なるλ=0.003点での
比較で **-1.61%**（ONよりわずかに改善）と符号が逆転している。これは(a)のLevelSEGateの
シーン依存性とあわせ、**causal_knn/AnchorCondNormによるcontext情報の寄与もシーン規模に
依存して変化する**可能性を示唆する。ただしgarden側は単一λ点の比較でありBD-Rateのような
曲線全体の評価ではないため、この逆転が本当にロバストな効果か、単一点のノイズかは
今後5点全てのON学習（`carl_retrain_bungee_mip360_2026-12`再開）後に要再検証。

### (e) garden/`context_OFF` のλ=0.001→0.002でのPSNR非単調
garden/`context_OFF` のみ、$\lambda$が0.001→0.002に増加（圧縮を強める方向）したにも
関わらずPSNRが27.37dB→27.45dBへわずかに**上昇**している（他の全config・全λ組ではPSNRは
単調減少）。`context_OFF/λ=0.001` は本バッチ中5回のNaN killを経て6回目のattemptで
収束したジョブであり、NaN再試行によるプロセス再起動（同一シード・同一コマンドで
最初からやり直し）が、最終的な収束先局所解にわずかな影響を与えた可能性が仮説として
考えられる（差は0.08dBとノイズの範囲内ではあるが、他の全ペアが厳密に単調減少する中で
唯一の例外）。

---

## 6. ファイル一覧

### 新規作成
- `paper/results/ablation_extra_2026-12/garden_ablation_raw_metrics.json` — garden、ON(1点)+5 OFF機構×5λの生データ
- `paper/results/ablation_extra_2026-12/garden_bd_rate_vs_ON.json` — garden、BD-Rate（全件`None`、理由付き）
- `paper/results/ablation_extra_2026-12/fig_ablation_garden.png` / `paper/figures/fig_ablation_garden.pdf` — garden RD曲線（5 OFF機構 + ON単一点）
- `paper/scripts/plot_fig_ablation_garden.py` — 上記figure生成スクリプト
- `paper/scripts/gather_ablation_extra_metrics.py` — 本レポートの全生データ・BD-Rate集計スクリプト（再現可能）
- `paper/results/ablation_extra_2026-12/final_report_5configs_2026-12-25.md` — 本レポート

### 更新（3機構ぶん追加、既存データは変更なし・完全一致を確認済み）
- `paper/results/ablation_extra_2026-12/lego_ablation_raw_metrics.json` — `context_OFF`/`anchor_cond_norm_OFF`/`reno_OFF` を追加（ON/`levelgate_OFF`/`causal_knn_OFF`は既存値と完全一致）
- `paper/results/ablation_extra_2026-12/lego_bd_rate_vs_ON.json` — 同上3機構分のBD-Rateを追加

### 既存のまま（本バッチ実行中に継続更新・最終状態）
- `paper/results/ablation_extra_2026-12/nan_retries_gpu0.jsonl`（3件）/ `nan_retries_gpu1.jsonl`（56件）
- `paper/results/ablation_extra_2026-12/timing_gpu0.jsonl`（18件）/ `timing_gpu1.jsonl`（32件）
- `paper/results/ablation_extra_2026-12/metadata_gpu0.jsonl` / `metadata_gpu1.jsonl`
- `paper/results/ablation_extra_2026-12/command_comparison_precheck.md`（既存、`levelgate_OFF`の事前チェック）
- `paper/results/ablation_extra_2026-12/fig_ablation_lego.png` / `paper/figures/fig_ablation_lego.pdf`（既存の2機構版、本レポートでは変更していない）
- `paper/scripts/plot_fig_ablation_lego.py`（既存、未変更）

### チェックポイント本体（`outputs/experiments/`配下、git管理外）
`outputs/experiments/ablation_extra_2026-12/{mipnerf360/garden,nerf_synthetic/lego}/{context_OFF,anchor_cond_norm_OFF,reno_OFF,levelgate_OFF,causal_knn_OFF}/lambda_{0.001..0.005}/`
配下の学習済みチェックポイント・訓練ログ・quant_eval結果（50ジョブ分）はコミット対象外。
