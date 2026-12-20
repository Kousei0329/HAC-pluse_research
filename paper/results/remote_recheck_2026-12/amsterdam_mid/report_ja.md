# BungeeNeRF amsterdam λ=0.002/0.003（CARL-GS）再調査レポート（2026-12-20）

学習のやり直し・`.tex`編集・既存ファイルの上書きはしていません。評価（INT8/FP32量子化のquant_eval生成）のみ実行しました。生成物はすべて `paper/results/remote_recheck_2026-12/amsterdam_mid/` 配下です。

## 1. 見つかったディレクトリとファイルの有無

`/workspace`上で、bungeenerf/amsterdamのλ=0.002・0.003のCARL-GSチェックポイントを捜索した結果、**3つの異なる実験ディレクトリ**が見つかりました。

| ディレクトリ | causal_knn | use_reno | 用途 |
|---|---|---|---|
| `outputs/experiments/hacplus_baseline_5pt/bungeenerf/amsterdam/` | **False** | **False** | HAC++ベースライン（比較手法。CARL-GSではない） |
| `hac_outputs/experiments/mipnerf_bungeenerf_lowhigh_reno_fp16_2026-09-19_10-51-33/bungeenerf/amsterdam/` | **True** | **True** | **CARL-GS（これが正しい探索対象）** |
| `hac_outputs/experiments/shrunk_causalknn_bungee_mip360_2026-10-15_07-09-07/bungeenerf/amsterdam/` | True | True | CARL-GS（λ=0.001/0.005のみ存在。λ=0.002/0.003なし） |

ユーザー背景情報にあった`outputs/experiments/shrunk_causalknn_bungee_mip360_midlambda/`という名前のディレクトリは、このPC（/workspace）には存在しませんでした（別PC上のパスだったと思われます）。代わりに、`hac_outputs/experiments/mipnerf_bungeenerf_lowhigh_reno_fp16_2026-09-19_10-51-33/`がCARL-GSのλ=0.002/0.003（および0.001・0.004・0.005も）を含む、実質的に同じ役割のディレクトリでした。

このCARL-GS用ディレクトリの6シーン（amsterdam, bilbao, hollywood, pompidou, quebec, rome）× λ=0.002/0.003について、ファイルの有無は以下の通り全て揃っていました。

| ファイル | 有無 |
|---|---|
| `point_cloud/iteration_30000/point_cloud.ply` | ○（全12組） |
| `point_cloud/iteration_30000/checkpoint.pth` | ○（全12組） |
| `bitstreams/xyz_gpcc.npz` | ○（全12組） |
| `reno_adapted.pt` | ○（全12組） |
| `quant_eval_int8*.json` | **×（全12組とも最初は無し）** — 本タスクで新規実行 |

`quant_eval_int8.json`が無かった理由: すでにこのディレクトリに対して`run_parta_eval_bungee_mip360.py`（このセッションの過去の作業で作成済みのスクリプト）による評価が一度試みられていましたが（`parta_eval.log`に記録あり）、現在の`/workspace`のコード（causal_knn 194次元・gate付き）と、このチェックポイントの版（192次元・gateなし）が食い違い、全78ジョブが`RuntimeError: size mismatch`で失敗していました。

## タスク2相当: コードの版

| scene | correction.0.weight shape | gate.weight | causal_knn_K | causal_knn_hidden_mult | mlp_grid_hidden_mult | anchor_rate_weight | seed | voxel_size |
|---|---|---|---|---|---|---|---|---|
| amsterdam | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし（旧コード） | 42 | 0.0 |
| bilbao | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし | 42 | 0.0 |
| hollywood | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし | 42 | 0.0 |
| pompidou | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし | 42 | 0.0 |
| quebec | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし | 42 | 0.0 |
| rome | (768, 192) 旧版 | なし | 8 | 8 | 8 | 引数自体なし | 42 | 0.0 |

6シーン全て同一版（旧版、混在なし）。`causal_knn_hidden_mult`/`mlp_grid_hidden_mult`は学習ログのNamespaceに現れず（当時はこのフラグ自体が存在せず、コード側のハードコード幅=8と一致）、評価時も8を指定（`run_parta_eval_bungee_mip360.py`のコメントに基づく、このセッション内で以前に検証済みの値）。

旧版チェックポイントのため、評価は `git archive f0610df^` で展開した旧コード（`/tmp/hacplus_oldcode_f0610df_parent`、リポジトリ外の一時ディレクトリ）で実行しました。なお旧版の`eval_quant_variant.py`に`--save_all_images`の重複引数登録バグがあり、そのままでは起動できなかったため、この一時コピーの中でのみ重複定義を1箇所削除して動作させています（リポジトリ本体のファイルは一切変更していません）。

## 2. λ=0.002/0.003 amsterdamの旧サイズ・新サイズ・psnr、6シーン平均

新サイズ = INT8のtotal_size_MB − estimate_final_bits_logのanchor値 + 実際のxyz_gpcc.npzサイズ。
想定通り、全12組で anchor推定値は **0.0001MB**（voxel_size=0学習によるestimate_final_bits()側の過小評価）でした。

| scene | λ | psnr | 旧size(INT8) | 実際のanchor(MB) | 新size(INT8) |
|---|---|---|---|---|---|
| amsterdam | 0.002 | 27.3179 | 16.6201 | 1.2653 | 17.8853 |
| amsterdam | 0.003 | 27.0972 | 13.0235 | 1.1678 | 14.1912 |
| bilbao | 0.002 | 28.1633 | 13.0043 | 0.7264 | 13.7306 |
| bilbao | 0.003 | 28.1756 | 10.2395 | 0.6757 | 10.9151 |
| hollywood | 0.002 | 24.8561 | 13.9473 | 0.6846 | 14.6318 |
| hollywood | 0.003 | 24.6405 | 11.4815 | 0.7047 | 12.1861 |
| pompidou | 0.002 | 25.8544 | 14.5094 | 1.0037 | 15.5130 |
| pompidou | 0.003 | 25.6098 | 11.7901 | 0.8244 | 12.6144 |
| quebec | 0.002 | 30.2861 | 11.5992 | 0.8177 | 12.4168 |
| quebec | 0.003 | 30.0011 | 9.3493 | 0.7659 | 10.1151 |
| rome | 0.002 | 26.7366 | 14.6133 | 1.0687 | 15.6819 |
| rome | 0.003 | 26.4557 | 11.7745 | 0.9743 | 12.7487 |

**6シーン平均（INT8ベース）と論文値の比較**

| λ | psnr平均 | 旧size平均(INT8) | 新size平均(INT8) | 旧size平均(FP32) | 論文値(PSNR / サイズ) |
|---|---|---|---|---|---|
| 0.002 | 27.2024 | 14.0489 | **14.9766** | 16.6611 | 27.196 / 14.887 |
| 0.003 | 26.9966 | 11.2764 | **12.1284** | 13.8899 | 26.990 / 12.030 |

**psnrは論文値とほぼ完全一致**（差0.006〜0.007dB、丸め誤差レベル）。**サイズは「新size（位置情報を実測で置き換えたINT8）」が論文値に最も近い**（差 +0.090MB / +0.098MB、相対誤差0.6〜0.8%）。旧size(INT8)は論文値よりかなり小さく（-0.84/-0.75MB）、旧size(FP32)は逆にかなり大きい（+1.77/+1.86MB）ため、論文の数値は「FP32」という表ラベルにもかかわらず、実質的には**位置情報を適切に数えたINT8相当の値**に近いことが分かりました。

これは直前のタスク（λ=0.001/0.005の位置情報サイズ修正、コミット`b2c2ea9`）で採用した補正方法（推定anchorを実測`xyz_gpcc.npz`に置き換える）が、この独立した検証でも裏付けられたことを意味します。

## 3. 見つからなかったもの

基本的に全て見つかり、評価も完了しました。強いて言えば:
- ユーザー背景情報にあった`outputs/experiments/shrunk_causalknn_bungee_mip360_midlambda/`は本PC上には存在しませんでした（上記の通り、別ディレクトリ`mipnerf_bungeenerf_lowhigh_reno_fp16_2026-09-19_10-51-33/`が実質的に同じ内容を持っていました）。
- 論文表の値が厳密にどちらの計算式（旧size系かFP32系か）から来ているかは、完全な再現（0.09MB差）までは至っておらず、「ほぼ一致するが数値はこのセッションで独自に再計算したもの」という位置づけです。差の残り0.09MBは、評価時の浮動小数点丸めや、当時の評価実行環境のわずかな違いによるものと推測されますが、断定はできません。

## 4. 作成したファイル一覧

すべて `paper/results/remote_recheck_2026-12/amsterdam_mid/` 配下。

- `quant_eval_{fp32,int8}_{scene}_{lambda}.json`（scene=amsterdam,bilbao,hollywood,pompidou,quebec,rome / lambda=0.002,0.003 の全24ファイル）
- `eval_{fp32,int8}_{scene}_{lambda}.log`（対応する実行ログ、計24ファイル）
- `amsterdam_mid_summary.json`（上記テーブルの集計結果）
- `report_ja.md`（本レポート）

## 5. git commit

本レポート作成後、上記ファイルをまとめて1コミットでpushしました（コミットハッシュは本レポートの下のコミットログを参照）。
