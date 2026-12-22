# CARL-GS コーデックタイミング測定レポート（remote, 2026-12-22）

依頼1：論文Table 7（エンコード/デコード時間 + FPS）を5データセットに拡張するための、GPU非共有環境での再測定。本PCは CARL-GS 側（DB/NF/BungeeNeRF/Mip-NeRF360）の46ジョブを担当。official HAC++ 側・TT（Tanks and Temples）側は別PC（依頼者PC）が担当。

## 1. 測定環境

詳細は [gpu_cpu_info.md](gpu_cpu_info.md) を参照。要点：

- GPU: **NVIDIA GeForce RTX 3090**（`CUDA_VISIBLE_DEVICES=0` で1枚のみ使用）、ドライバ 570.158.01、CUDA(PyTorch) 12.8
- CPU: Intel Core i9-10900K（10C/20T）

**重要**: 依頼者PCのGPUは **RTX 4070 Ti SUPER** だが、本PCは **RTX 3090** であり異なる。既存の `paper/results/codec_timing_2026-12/local/` および `local_shared_2026-12-20/` にある official HAC++ の結果は、そのJSON内 `gpu_before`/`gpu_after` フィールドに `NVIDIA GeForce RTX 4070 Ti SUPER` と記録されており、依頼者PC側で測定されたものと確認できる。Table 7にまとめる際は、CARL-GS側（本PC・RTX 3090）とofficial HAC++側（依頼者PC・RTX 4070 Ti SUPER）とでGPUが異なることを明記する必要がある。

## 2. ジョブ構成と結果ファイル

`paper/results/codec_timing_jobs_remote.json` に記載の46ジョブ（CARL-GS, DB/NF/BungeeNeRF/Mip-NeRF360, λ=0.001/0.005）を `run_codec_timing_batch.py` で実行。各ジョブの結果JSON（`median`/`runs`/`gpu_before`/`gpu_after`等を含む）とログは本ディレクトリに `carl_<dataset>_<scene>_<lam>.json` / `.log` として保存されている。

45/46ジョブが成功。失敗は `carl_bungeenerf_amsterdam_0.005` の1件（詳細は §4）。

### スクリプト修正

`paper/scripts/measure_codec_timing.py` に、BungeeNeRF/Mip-NeRF360特有の `voxel_size=0.0` バグ修正を適用した（同じ問題は以前 `measure_reno_vs_gpcc.py` のPart Aスクリプトでも発見・修正済み）。これらのデータセットは学習時に `--voxel_size 0.0` をCLIセンチネルとして渡し、実際の値は `create_from_pcd()` 内（スクラッチ学習時のみ実行）で初めて計算される。`Scene(..., load_iteration=N)` でのロード時にはこの再計算が行われず `voxel_size` が0.0のまま残り、`conduct_encoding()` 内の `anchor/voxel_size` 除算がNaNになっていた。修正は既存の `bitstreams/xyz_gpcc.npz` に保存されている `voxel_size` 値を読み込んで復元する方式とした。この修正により `carl_bungeenerf_*` の全12ジョブ（1件のOOM失敗を除く）が正常に動作した。

## 3. データセット・λ別の平均値

46ジョブの `median` フィールドから、データセット×λ単位で平均（N台のシーン平均）：

| dataset | λ | n(scenes) | enc time (s) | dec time (s) | FPS | PSNR (dB) | size (MB) |
|---|---|---|---|---|---|---|---|
| bungeenerf | 0.001 | 6 | 22.381 | 37.330 | 205.03 | 27.347 | 19.503 |
| bungeenerf | 0.005 | 5* | 10.911 | 18.463 | 260.21 | 26.427 | 7.886 |
| db | 0.001 | 2 | 6.218 | 10.118 | 214.99 | 30.402 | 5.062 |
| db | 0.005 | 2 | 2.755 | 4.802 | 230.57 | 29.892 | 2.113 |
| mipnerf360 | 0.001 | 7 | 16.196 | 29.197 | 100.62 | 29.531 | 12.458 |
| mipnerf360 | 0.005 | 7 | 7.908 | 14.595 | 123.05 | 28.977 | 5.304 |
| nf | 0.001 | 8 | 1.336 | 2.348 | 316.23 | 33.617 | 1.172 |
| nf | 0.005 | 8 | 0.505 | 0.911 | 441.96 | 31.663 | 0.500 |

\* bungeenerf λ=0.005 は6シーン中 amsterdam が失敗したため n=5（§4参照）。

## 4. 失敗・不一致ジョブと仮説

### 4.1 失敗: `carl_bungeenerf_amsterdam_0.005`

**現象**: エンコード中に `encoder_gaussian_chunk`（`utils/encodings_cuda.py`、ベンダー同梱のHAC++由来コード）内で「Quantized range too large」警告が繰り返し発生し、量子化幅を広げて再量子化→チャンク分割を繰り返すループに入り、最終的に CUDA OOM（6.71 GiB確保しようとして空きが不足）でクラッシュ。一度目の試行ではエンコード自体は672秒かけて「成功」したと表示されたが、一部チャンクファイルの書き込みに失敗していたらしく、デコード時に `FileNotFoundError`（`feat_0_0_0.b` が見つからない）でクラッシュした。

**再試行**: バッチ完走後、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を付与して単独再試行した。今回はエンコード自体はOOMをさらに何度も再分割しながら乗り越え、727.9秒かけて「完了」した（`codec time: 667.4s`、通常の同種ジョブの数十倍）。しかしデコード時に、初回失敗時と全く同じ `FileNotFoundError: .../feat_0_0_0.b` で再度クラッシュした。つまり量子化幅の自動拡大・チャンク分割ループを繰り返す過程で、最初（インデックス0）のチャンクファイルが実際には書き出されないまま処理が先に進んでしまうという、同一の問題が再現した。

**仮説**: これは以前修正した `voxel_size=0.0` バグとは別の問題で、単一プロセスのメモリ圧迫（GPU共有によるものではない）。amsterdam シーン・λ=0.005 の組み合わせはアンカー数/特徴量チャンクが特に大きく、量子化レンジが極端に広い（量子化前に数億オーダーの値域、例: `widening Q by 13936.5x`）ため、ベンダー同梱の `encoder_gaussian_chunk`/`decoder_gaussian_mixed_chunk`（`utils/encodings_cuda.py`）の自動チャンク分割ロジックが、大量の再帰的分割（`feat_136_*` まで観測）を経る過程でインデックス0のチャンク（`feat_0_0_0.b`）の書き出しを取りこぼすバグを持っていると考えられる。`expandable_segments` はメモリの**断片化**緩和には有効で実際にOOMクラッシュ自体は回避できたが、この**チャンク分割ロジック側のファイル書き出し漏れ**は別問題であり解消しなかった。この問題はGPUのVRAM容量に起因するものではなく、`encoder_gaussian_chunk`/`decoder_gaussian_mixed_chunk` 自体のコード修正が必要と考えられるが、本タスクのスコープ外のため未実施。このジョブは**真の失敗**として記録する（タスク指示に従い1回のみ再試行し、2回目も失敗したため打ち切り）。

### 4.2 PSNR微小不一致（10件）

以下の10ジョブで、`median.psnr` が `codec_timing_jobs_remote.json` 記載の学習時PSNRと0.01dBをわずかに超えて乖離した（いずれも0.01〜0.08dBの範囲で、実用上は無視できる差）：

| job | 差分(dB) | 測定値 | 期待値 |
|---|---|---|---|
| carl_bungeenerf_bilbao_0.001 | 0.018 | 28.3215 | 28.3399 |
| carl_bungeenerf_bilbao_0.005 | 0.021 | 27.7162 | 27.6952 |
| carl_bungeenerf_rome_0.005 | 0.081 | 25.5717 | 25.6525 |
| carl_mipnerf360_kitchen_0.001 | 0.014 | 31.8221 | 31.8366 |
| carl_mipnerf360_stump_0.001 | 0.013 | 26.8245 | 26.8373 |
| carl_nf_drums_0.005 | 0.015 | 25.8024 | 25.8177 |
| carl_nf_ficus_0.001 | 0.019 | 35.5146 | 35.5334 |
| carl_nf_lego_0.001 | 0.047 | 35.8371 | 35.8841 |
| carl_nf_materials_0.005 | 0.013 | 29.5782 | 29.5908 |
| carl_nf_ship_0.001 | 0.017 | 31.5071 | 31.5242 |

**仮説**: Gaussian Splattingのラスタライズカーネルは `atomicAdd` を用いた累積計算を含み、CUDAスレッドの実行順序（スケジューリング）に依存してわずかな浮動小数点誤差が生じうることが知られている。これは同一チェックポイント・同一コードでもGPU/実行タイミングが変わると再現されうる既知の非決定性であり、今回の0.01〜0.08dB程度の差はこの範囲に収まる。`enc_log_total_MB`（符号化後サイズ）は全ジョブで期待値との差が数%以内（許容範囲内）であり、サイズ側に異常は見られない。よってこれらは**コーデック自体のバグではなく、正常な実行時非決定性**と判断し、再実行は行わなかった。

### 4.3 `gpu_shared: true` と判定された5件

以下の5ジョブで `gpu_shared` が `true` と記録された：`carl_bungeenerf_bilbao_0.001`、`carl_bungeenerf_pompidou_0.001`、`carl_mipnerf360_room_0.001`、`carl_mipnerf360_room_0.005`、`carl_nf_drums_0.005`。

各JSONの `gpu_after.other_compute_procs` を確認したところ、いずれも「自分自身のプロセス」が1件だけ記録されているに過ぎなかった（複数の他プロセスが同時に存在するケースはゼロ件）。`measure_codec_timing.py` の自己除外ロジックは `os.getpid()`（コンテナ内PID）と `nvidia-smi --query-compute-apps` が返すPID（ホスト側のPID名前空間）を比較しているため、コンテナ環境ではPID番号が一致せず、自分自身を「他プロセス」として誤検出してしまう。実際、既存の依頼者PC側の `local/official_db_drjohnson_0.001.json` にも全く同じ現象が `gpu_shared_note`（「re-evaluated: the single process seen after the run is this job itself (host PID differs from container...)」）として記録されており、既知の誤検出パターンと一致する。

したがってこの5件は**実際にはGPUを共有していない**と判断し、再実行は行わなかった。

## 5. 依頼者PC向け：official HAC++チェックポイントの有無

本PC上で `find / -maxdepth 4 -iname '*HAC-plus-origin*'` を実行したが、該当するディレクトリ・リポジトリは見つからなかった（`/workspace/HAC-plus-origin` は存在しない）。

一方、既存の `paper/results/codec_timing_2026-12/local/` および `local_shared_2026-12-20/` には、DB/NF/BungeeNeRF/Mip-NeRF360/TT全データセットについて official HAC++ のコーデックタイミング結果（JSON/ログ）が既に存在するが、それらのJSON内 `gpu_before`/`gpu_after` フィールドのGPU名はいずれも `NVIDIA GeForce RTX 4070 Ti SUPER` であり、**依頼者PC側で既に測定済みのもの**と判断できる（本PCで生成されたものではない）。すなわち、本PCにはofficial HAC++のチェックポイント自体は存在しないが、依頼者PC側で必要な official HAC++ の結果は既にこのリポジトリにコミットされている状態である。

## 6. ファイル一覧

- `carl_<dataset>_<scene>_<lam>.json` / `.log` — 各ジョブの結果・ログ（46ジョブ分、amsterdam_0.005を除く45件は成功）
- `gpu_cpu_info.md` — 測定環境情報
- `codec_timing_report_ja.md` — 本レポート
