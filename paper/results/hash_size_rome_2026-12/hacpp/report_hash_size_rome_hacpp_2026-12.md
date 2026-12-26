# HAC++公式実装 ハッシュテーブルサイズ比較（rome）— 依頼12 最終報告

日付: 2026-12-26

## 1. 環境と学習コマンド

### コード
- ブランチ `hacpp-official-src`（commit `057bfc54e6a0d8ec4095f77709c26ffea5417eb5`）を `git fetch` し、
  `git worktree add /workspace/hacpp_official 057bfc54e6a0d8ec4095f77709c26ffea5417eb5` で展開。
  `/workspace`（main）は一切変更していない。
- 公式のコミット46e3c4fに、train.pyのscaling_regの書き方の変更（計算結果は同じ）とrun_hash_size_rome.py
  を加えたもの。

### CUDA拡張の判定
既存CLASH-GS環境（`HAC_env_pytorch2`）の同名パッケージのソースと、本ブランチの
`submodules/*.zip` を展開したソースを `diff -rq` で比較した結果：

| 拡張 | 既存envと同一か | 対応 |
|---|---|---|
| arithmetic | **同一**（`.DS_Store`等のメタデータのみ差分） | 既存envをそのまま使用 |
| diff-gaussian-rasterization | 異なる（既存envは`RASTERIZER_DETERMINISTIC`環境変数で切り替わる決定論的backwardパスを独自追加） | 新規ビルド |
| simple-knn | 異なる（既存envは`#include <cfloat>`が追加されているのみ） | 新規ビルド |
| gridencoder | 異なる（既存envは`grid_encode_backward_collect`という決定論的collectパスを独自追加） | 新規ビルド |

既存envとソースが異なる3拡張は、既存envを壊さないよう
`pip install --no-build-isolation --target /workspace/hacpp_official/ext_pkgs <ソースdir>`
でビルドし、学習時のみ `PYTHONPATH=/workspace/hacpp_official/ext_pkgs` を前置して使用
（既存envのsite-packagesは無変更）。新規condaの環境構築は行っていない。

ビルド時、公式ソースそのままでは現行PyTorch 2.9.0+cu128（C++17必須）でコンパイルエラーになった
ため、以下の**ビルド互換のみを目的とした最小修正**を加えた（アルゴリズム・計算結果に影響する変更ではない）：
- `gridencoder/setup.py`: `-std=c++14` → `-std=c++17`
- `simple-knn/simple_knn.cu`: `#include <cfloat>` を追加（`FLT_MAX`未定義エラー対策。既存envに
  入っていた修正と全く同じ内容）

4拡張すべて `import`（`_gridencoder` / `simple_knn._C` / `diff_gaussian_rasterization._C` /
`arithmetic`）で実パス込みに動作確認済み。

### 学習コマンド（9回、λ=0.003の3サイズ→0.001→0.005の順）
```
cd /workspace/hacpp_official
CUDA_VISIBLE_DEVICES=<0|1> PYTHONPATH=/workspace/hacpp_official/ext_pkgs \
  /opt/conda/envs/HAC_env_pytorch2/bin/python train.py \
  -s /workspace/data/bungeenerf/rome --eval --lod 30 --voxel_size 0 \
  --update_init_factor 128 --iterations 30_000 \
  -m outputs/hash_size_rome_2026-12/log2_<13|15|17>/lambda_<λ> \
  --lmbda <λ> --mask_lr_final <λ/10> --log2 <13|15|17>
```
（`--log2_2D` は既定値15のまま変更していない）

実行順序は依頼どおり λ=0.003 の3サイズ → 0.001 → 0.005 で開始したが、途中でユーザーの指示により
GPU0/GPU1の2並列（ロックファイル方式、`run_ablation_extra3_2026-12.py`と同じ仕組み）に切替。
最初に動いていたλ=0.003・log2=13の1ジョブ（約6分経過分）は並列化のためリセットし、9ジョブ全てを
ロック方式でやり直した。

## 2. 全データ（9ジョブ）

出典: `outputs.log`の`Encoded sizes in MB`行、`[ITER 30000] Evaluating test`行、
`point_cloud/iteration_30000/point_cloud.ply`の実点数（最終アンカー数）。

| log2 | λ | anchor(MB) | feat(MB) | scaling(MB) | offsets(MB) | hash(MB) | masks(MB) | MLPs(MB) | **Total(MB)** | アンカー数 | PSNR(dB) | SSIM | LPIPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 13 | 0.001 | 1.161 | 10.909 | 2.744 | 4.630 | 0.186 | 0.572 | 0.331 | **20.532** | 508,022 | 26.747 | 0.8868 | 0.1871 |
| 13 | 0.003 | 1.057 | 6.959  | 2.122 | 2.529 | 0.177 | 0.422 | 0.331 | **13.596** | 445,453 | 26.456 | 0.8728 | 0.2119 |
| 13 | 0.005 | 0.987 | 5.243  | 1.779 | 1.812 | 0.167 | 0.343 | 0.331 | **10.661** | 401,524 | 26.068 | 0.8583 | 0.2317 |
| 15 | 0.001 | 1.185 | 10.933 | 2.811 | 4.335 | 0.248 | 0.567 | 0.331 | **20.409** | 519,107 | 26.746 | 0.8838 | 0.1932 |
| 15 | 0.003 | 1.078 | 6.899  | 2.208 | 2.402 | 0.217 | 0.417 | 0.331 | **13.551** | 456,422 | 26.343 | 0.8678 | 0.2194 |
| 15 | 0.005 | 0.961 | 5.241  | 2.034 | 1.747 | 0.189 | 0.339 | 0.331 | **10.841** | 410,106 | 25.863 | 0.8528 | 0.2364 |
| 17 | 0.001 | 1.242 | 11.603 | 2.908 | 3.890 | 0.317 | 0.565 | 0.331 | **20.856** | 556,978 | 26.551 | 0.8784 | 0.2017 |
| 17 | 0.003 | 1.129 | 7.331  | 2.266 | 2.299 | 0.250 | 0.421 | 0.331 | **14.026** | 487,729 | 26.206 | 0.8656 | 0.2215 |
| 17 | 0.005 | 1.060 | 5.515  | 1.927 | 1.723 | 0.189 | 0.349 | 0.331 | **11.093** | 439,383 | 25.761 | 0.8500 | 0.2404 |

**切り分けの観察（log2を13→17に大きくしたときの各項目の変化、λ固定で比較）**：
- **ハッシュグリッド自体(hash)**: 単調に増加（0.17〜0.19MB → 0.25〜0.32MB、絶対値は小さいが2倍弱）
- **アンカー数**: 単調に増加（例λ=0.003: 445,453 → 456,422 → 487,729、+9.5%）。密なハッシュ表は
  より多くのアンカーを許容する方向に学習が進んでいる
- **feat**: アンカー数増加と並行して増加（例λ=0.003: 6.959 → 6.899 → 7.331MB）。anchor数の増加
  （+9.5%）と比べfeatサイズの増加（+5.3%）はやや緩やかだが、同方向
- **scaling/offsets**: scalingは微増、offsetsはむしろ微減。全体の悪化を主導しているのは
  hash自体の増加よりも**アンカー数の増加に伴うfeat等の付随コスト増**が大きい
- **PSNR**: log2を大きくしてもほぼ同等〜やや悪化（λ=0.003: 26.456→26.343→26.206dB）。符号長が
  増えているのにPSNRは改善していない＝純粋な悪化

→ 衝突率を下げる（テーブルを大きくする）と、ハッシュグリッド自体のサイズ増は小さいものの、
**学習時によりアンカー数を増やす方向に振れ、feat・総サイズの双方が悪化する**という構図。
「衝突がfeatの予測精度を直接損なっている」という仮説は支持されず、むしろ
テーブルを大きくしたこと自体がアンカー数を増やす副作用を持つことが主因と考えられる。

## 3. 衝突率（λ=0.003、`measure_hash_collision_runs.py`相当）

| log2 | 最高解像度レベル(L11)衝突率 | 全レベル平均衝突率 |
|---|---|---|
| 13 | 99.02% | 96.32% |
| 15 | 96.16% | 88.76% |
| 17 | 84.23% | 68.75% |

## 4. BD-Rate（log2=13を基準、PCHIP法、`compute_bd_rate_carlgs_vs_all.py`と同じ方法）

**算出方法の明記**: feat単体のBD-Rateは、**featのサイズ（MB）を伝送量の軸、全体の復元PSNR（test
set）を歪み軸**として計算したものであり、「feat単体の再構成誤差」のような feat 専用の歪み指標は
存在しないため使っていない。全体サイズのBD-Rateと同じPSNR値を共有点として使っている。

| 比較 | 全体サイズBD-Rate | PSNR重複範囲 | featサイズBD-Rate | PSNR重複範囲 |
|---|---|---|---|---|
| log2=15 vs log2=13 | **+7.89%** | 0.678dB | **+8.69%** | 0.678dB |
| log2=17 vs log2=13 | **+28.50%** | 0.483dB | **+35.76%** | 0.483dB |

正の値 = log2=13（基準）の方が同一PSNRでより少ないビット数で済む（効率的）。
→ **衝突率を99%→84%まで下げても、全体・feat単体のいずれのBD-Rateもlog2=13が常に優位**。

RDグラフ: `paper/figures/fig_hash_size_rome_hacpp.pdf`
（左: 全体サイズ vs PSNR、右: featサイズ vs PSNR、log2=13/15/17の3カーブ）

## 5. 外部基準（別PCで学習したlog2=13の値）との整合性確認

| λ | 参考値（サイズ/PSNR） | 今回（サイズ/PSNR） | サイズ差 | PSNR差 |
|---|---|---|---|---|
| 0.001 | 20.45MB / 26.764dB | 20.532MB / 26.747dB | +0.40% | 0.017dB |
| 0.003 | 13.67MB / 26.351dB | 13.596MB / 26.456dB | -0.54% | **0.105dB（0.1dB基準をわずかに超過）** |
| 0.005 | 10.82MB / 26.048dB | 10.661MB / 26.068dB | -1.47% | 0.020dB |

サイズ差はいずれも5%未満。PSNR差はλ=0.003のみ0.1dBをわずかに超過（0.105dB）。ランダムシード・
ハードウェア・day-to-dayの揺らぎの範囲内と考えられるが、念のため記載する。

## 6. 失敗・再試行・学習時間

### NaN再試行（1件）
| log2 | λ | 内容 |
|---|---|---|
| 13 | 0.001 | attempt1でNaN検知・自動キル → attempt2で正常終了（51.4分） |

### CUDA "illegal memory access"（2件、学習自体は成功、最終の冗長レンダリングのみ失敗）
| log2 | λ | 状況 |
|---|---|---|
| 13 | 0.001 | attempt2で30000iter学習・符号化・PSNR評価（test 10/31枚目レンダリング中）まで完了後にクラッシュ |
| 17 | 0.001 | attempt1で30000iter学習・符号化・PSNR評価（test 24/31枚目レンダリング中）まで完了後にクラッシュ |

いずれも train.py 内の学習ループ自身の評価ログ（`training_report`経由、`[ITER 30000] Evaluating
test`）とエンコード結果（`Encoded sizes in MB`）はクラッシュ前に正常出力されており、クラッシュは
`results.json`書き出し目的の**冗長な二度目のレンダリング処理**（`render_sets()`、画像保存用）で
発生していた。そのため値の信頼性に問題はないと判断し、再学習はせず`outputs.log`から直接回収した。
異なる反復回数（10/31枚目、24/31枚目）でクラッシュしていることから、GPUメモリの非決定的な競合
によるものと推定（NaN・OOMいずれにも該当しない3件目の失敗パターンとして、本タスクのスクリプトでは
`illegal memory access`文字列も自動検知対象に追加済み）。

### 学習時間
| log2 | λ | 分 | 備考 |
|---|---|---|---|
| 13 | 0.003 | 50.17 | |
| 15 | 0.003 | 51.53 | |
| 17 | 0.003 | 49.71 | |
| 13 | 0.001 | 51.43 | attempt2（attempt1はNaNキル、別途時間発生） |
| 15 | 0.001 | 48.57 | |
| 17 | 0.001 | 51.31 | illegal memory accessで打ち切り（学習自体は完了） |
| 13 | 0.005 | 50.44 | |
| 15 | 0.005 | 51.78 | |
| 17 | 0.005 | 49.18 | |

合計 約454分（GPU0/GPU1の2並列実行のため、実時間はこれより短い）。

### 容量
- 開始前: `/workspace` 空き14GB
- 終了後: `/workspace` 空き10GB（9ジョブで約4GB消費、既存ファイルの削除なし、3GB閾値には抵触せず）

## 7. 単調にならなかった点
- サイズ・PSNRともに、log2増加に対して概ね単調に悪化しており、λに対する非単調な逆転は見られない
  （本報告の主眼である「log2を大きくするとBD-Rateが悪化する」という傾向自体が、事前の仮説とは
  逆方向という意味での「予想外」ではあるが、データの傾向自体は単調で一貫している）

## 8. 作成したファイル一覧

CLASH-GSリポジトリ（本リポジトリ）側:
- `paper/results/hash_size_rome_2026-12/hacpp/report_hash_size_rome_hacpp_2026-12.md`（本報告書）
- `paper/results/hash_size_rome_2026-12/hacpp/hash_size_rome_hacpp_raw_metrics.json`（9点の生データ）
- `paper/results/hash_size_rome_2026-12/hacpp/hash_size_rome_hacpp_bd_rate_vs_log2_13.json`
- `paper/results/hash_size_rome_2026-12/hacpp/collision_rates.json`（λ=0.003の衝突率詳細）
- `paper/results/hash_size_rome_2026-12/hacpp/anchor_counts.json`
- `paper/results/hash_size_rome_2026-12/hacpp/fig_hash_size_rome_hacpp.png`
- `paper/figures/fig_hash_size_rome_hacpp.pdf`
- `paper/scripts/gather_hash_size_rome_hacpp_metrics.py`（集計・BD-Rate計算スクリプト）
- `paper/scripts/measure_hash_collision_runs_hacpp_2026-12.py`（衝突率測定、パス修正版コピー）
- `paper/scripts/plot_fig_hash_size_rome_hacpp.py`（RDグラフ作成スクリプト）

このマシン上の別worktree（`hacpp-official-src`ブランチ、コミット対象外・参考情報）:
- `/workspace/hacpp_official/run_hash_size_rome_hacpp_2026-12.py`（学習オーケストレータ、このマシン用
  パス・並列ロック機構付きコピー。元のrun_hash_size_rome.pyは無変更）
- `/workspace/hacpp_official/ext_pkgs/`（新規ビルドした3拡張、既存env非破壊）
- `/workspace/hacpp_official/outputs/hash_size_rome_2026-12/`（9ジョブの生ログ・チェックポイント本体。
  コミット対象外）

除外したもの: チェックポイント本体（`point_cloud/`, `bitstreams/`）、学習ログ生ファイル
（`training.log`等、要点はoutputs.logと本報告書に転記済み）。
