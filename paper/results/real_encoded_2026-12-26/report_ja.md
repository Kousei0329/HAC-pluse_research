# HALO-GS（CARL-GS）実チェックポイントの算術符号化サイズ測定（42点＋追加1点、学習なし）

## 追加1点：BungeeNeRF amsterdam λ=0.005（失敗・原因調査のみ、コード変更なし）

**結論：失敗。原因はチェックポイントの破損でもGPU競合でもなく、旧コード（`/hac_pre_f0610df`、f0610df親コミット）
自体の持つバグ（この特定チェックポイントでのみ顕在化）。修正にはコードの変更が必要なため、何も変更せず原因のみ
報告する。**

### 調査手順と結果
1. チェックポイント自体は健全：`point_cloud.ply`の点数（409,487）が学習時ログの`N_anchor=409487`と一致、
   `bitstreams/`（964ファイル）・`reno_adapted.pt`・`checkpoint.pth`すべて揃っている。学習時の最終評価
   （`outputs.log`の`Evaluating test`）のPSNRは26.576337937385805で、指定値26.5763と完全に一致。
   学習時点での符号化（`estimate_final_bits`経由、`Encoded sizes in MB`行）もTotal 10.2529MB、EncTime
   11.9668秒で正常終了しており、チェックポイントは壊れていない。
2. GPUを他プロセスと共有していない状態（`nvidia-smi`で確認：空き24GB×2、他プロセスなし）で
   `measure_codec_timing.py`を単独実行したが、**前回と全く同じ場所・同じエラーで再現**した：
   ```
   Traceback ...
     File ".../encodings_cuda.py", line 384, in decoder_gaussian_mixed
       with open(file_name, 'rb') as fin:
   FileNotFoundError: [Errno 2] No such file or directory: '/tmp/.../feat_0_0_0.b'
   ```
   → GPU競合や一時ディレクトリ・ディスク容量が原因ではない（再現性100%）。
3. ログを精査した結果、根本原因は次の2点の組み合わせ：
   - このチェックポイントは、予測されるfeatのmean/scaleの分布が異常に広い（`scale: 0.1410/73.6045`
     ――std=73.6。他の成功した35点は概ね1前後）。そのため各3000アンカーごとの量子化レンジが上限60000を
     大幅に超え（最大6億超）、ほぼ全チャンクで`widening Q`（意図された正常なフォールバック）が発生する。
   - モデル本体＋全アンカー分のcausal-KNNコンテキスト事前計算だけでGPUメモリを約18.2〜18.8GB
     （23.57GB中）消費しており、`widening Q`後の広いレンジに対する`arithmetic.calculate_cdf`の計算が
     追加で6.71GiBを要求するため、ほぼ全チャンクでCUDA OOMになる。
   - **ここで`utils/encodings_cuda.py`の`encoder_gaussian_mixed`（featの符号化に使われる関数）に
     既存のバグがある**：CUDA OOMを検知すると、データを2分割して`_part0.b`/`_part1.b`という別名の
     ファイルに再帰的に書き込むフォールバックに入る（266〜341行目）。しかし対応する復号関数
     `decoder_gaussian_mixed`/`decoder_gaussian_mixed_chunk`には`_part0.b`/`_part1.b`を読む仕組みが
     一切なく、常に元の想定ファイル名だけを開こうとする。そのため符号化自体は例外を出さず
     「成功」するが、実際には想定ファイル（`feat_0_0_0.b`等）が一つも作られず、復号時に
     `FileNotFoundError`になる。
   - 同じ60000レンジ超過の処理を行う兄弟関数`encoder_gaussian`（scaling/offsets用）には、まさにこの
     問題を避けるための既存コメントがある：「分割は復号側に`_part0.b`/`_part1.b`を読む対応がないので
     機能しない」（`encodings_cuda.py` 463〜468行目）。`encoder_gaussian_mixed`のOOM時フォールバックは
     この注意が反映されておらず、同じ欠陥を持つ。
   - このチェックポイントの最初のfeatチャンク（`feat_0_0_0.b`）から既にOOM+分割フォールバックに
     入るため、復号時に最初に開こうとするファイルから見つからない。
4. 原因はコード側（`utils/encodings_cuda.py`の`encoder_gaussian_mixed`のOOMフォールバックが
   `encoder_gaussian`と違って分割ファイル名方式のままになっている点）にあり、修正には既存ファイルの
   変更が必要なため、**指示どおり何も変更していない**。

### 報告項目
- `median.enc_log_total_MB`：N/A（復号前にクラッシュしたため算出不可）
- `median.psnr`／期待PSNRとの差：N/A（同上）
- `gpu_shared`：false（GPU完全排他、他プロセスなしで実行し再現を確認）
- 失敗ログ：`paper/results/real_encoded_2026-12-26/remote/carl_bungeenerf_amsterdam_0.005_FAILED.log`
  （末尾は上記Tracebackのとおり）

---

# HALO-GS（CARL-GS）実チェックポイントの算術符号化サイズ測定（42点、学習なし）

## 実行概要
- リポジトリ：`/workspace`（origin/mainの最新、`f4f0caf8...`）をHAC-plusとして使用。学習はしていない
- `paper/scripts/run_codec_timing_batch.py` で42ジョブを順に実行（`--repeats 1`、GPUが他プロセスで使用中の
  間は自動待機）
- Part A（30点、現行コード）：`--carl_repo_dir /workspace`
- Part B（12点、BungeeNeRF、`old_code: true`）：`git archive f0610df^` で取得した距離ゲート導入前のコードを
  `--old_repo_dir` に指定。チェックポイントの`causal_knn`／`mlp_grid`の隠れ層幅が現行コードのCLIデフォルト
  （`causal_knn_hidden_mult=2`, `mlp_grid_hidden_mult=4`）と合わず`state_dict`サイズ不一致でロード失敗したため、
  各ジョブの`"extra"`に`["--causal_knn_hidden_mult","8","--mlp_grid_hidden_mult","8"]`
  （旧コードの実際のデフォルト値）を指定して解決した（`jobs_remote.json`に反映済み、`measure_codec_timing.py`
  自体は未変更）
- 既存のチェックポイントディレクトリと`.tex`ファイルは変更していない。pushはしていない

## Part B（BungeeNeRF）のチェックポイント特定について
パスは記録されていなかったため、`reno_adapted.pt` と `bitstreams/` を持つ `bungeenerf/<scene>/lambda_<lam>`
ディレクトリを全探索し、候補を2つ発見した：

1. `hac_outputs/experiments/mipnerf_bungeenerf_lowhigh_reno_fp16_2026-09-19_10-51-33/bungeenerf/` — 6シーン×2λの
   12点が揃っている
2. `outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/`
   （一時停止中の別タスク `carl_retrain_bungee_mip360_2026-12` の出力。本タスクでは参照のみで変更していない）
   — λ=0.003中心に7点のみ（λ=0.002はrome以外欠落）

各候補ディレクトリの学習ログに記録済みのtest PSNR（`[ITER 30000] Evaluating test: ... PSNR`）を指定PSNRと比較した
結果、候補1は12点全てが指定値と小数第4位まで一致（差<0.0001dB）。候補2は7点全てが指定値と0.009〜0.035dB乖離し
一致しなかった。したがって候補1を**一意に**採用した（複数一致・推測による選定はしていない）。

## 結果（median、--repeats 1）

| dataset | scene | λ | enc_log_total_MB | psnr (measured) | psnr (expected) | diff (dB) | gpu_shared |
|---|---|---|---:|---:|---:|---:|---|
| db | drjohnson | 0.002 | 4.1756 | 29.7591 | 29.7579 | +0.0012 | False |
| db | drjohnson | 0.003 | 3.3027 | 29.7399 | 29.7412 | -0.0013 | False |
| db | drjohnson | 0.004 | 2.8060 | 29.5253 | 29.5382 | -0.0129 | False |
| db | playroom | 0.002 | 3.1648 | 30.9233 | 30.9272 | -0.0039 | False |
| db | playroom | 0.003 | 2.5251 | 30.6459 | 30.6523 | -0.0064 | False |
| db | playroom | 0.004 | 2.1795 | 30.7175 | 30.7225 | -0.0050 | False |
| nf | chair | 0.002 | 0.7670 | 34.4571 | 34.4627 | -0.0056 | False |
| nf | chair | 0.003 | 0.5783 | 33.6808 | 33.6898 | -0.0090 | False |
| nf | chair | 0.004 | 0.4754 | 32.8417 | 32.8441 | -0.0024 | False |
| nf | drums | 0.002 | 1.0195 | 26.2747 | 26.2719 | +0.0028 | False |
| nf | drums | 0.003 | 0.8697 | 26.2060 | 26.2021 | +0.0039 | False |
| nf | drums | 0.004 | 0.6654 | 26.0141 | 26.0144 | -0.0003 | False |
| nf | ficus | 0.002 | 0.6515 | 35.2079 | 35.2103 | -0.0024 | False |
| nf | ficus | 0.003 | 0.4944 | 34.5908 | 34.5924 | -0.0016 | **True** |
| nf | ficus | 0.004 | 0.4611 | 34.3879 | 34.3999 | -0.0120 | False |
| nf | hotdog | 0.002 | 0.5192 | 36.9023 | 36.9076 | -0.0053 | False |
| nf | hotdog | 0.003 | 0.4256 | 36.1946 | 36.1863 | +0.0083 | False |
| nf | hotdog | 0.004 | 0.3739 | 35.6174 | 35.6381 | -0.0207 | False |
| nf | lego | 0.002 | 0.9896 | 35.1773 | 35.1982 | -0.0209 | False |
| nf | lego | 0.003 | 0.7786 | 34.6172 | 34.6245 | -0.0073 | False |
| nf | lego | 0.004 | 0.6822 | 33.9126 | 33.9340 | -0.0214 | False |
| nf | materials | 0.002 | 0.9329 | 30.2986 | 30.2938 | +0.0048 | **True** |
| nf | materials | 0.003 | 0.8015 | 30.1112 | 30.1228 | -0.0116 | **True** |
| nf | materials | 0.004 | 0.6904 | 29.8784 | 29.8712 | +0.0072 | False |
| nf | ship | 0.002 | 1.0010 | 29.9802 | 29.9841 | -0.0039 | False |
| nf | ship | 0.003 | 1.0410 | 30.6406 | 30.6410 | -0.0004 | False |
| nf | ship | 0.004 | 0.6325 | 29.3425 | 29.3424 | +0.0001 | False |
| nf | mic | 0.002 | 0.4908 | 35.5000 | 35.5247 | -0.0247 | False |
| nf | mic | 0.003 | 0.3991 | 34.6465 | 34.6480 | -0.0015 | **True** |
| nf | mic | 0.004 | 0.3775 | 34.1327 | 34.1315 | +0.0012 | False |
| bungeenerf | amsterdam | 0.002 | 17.8869 | 27.3034 | 27.3179 | -0.0145 | False |
| bungeenerf | amsterdam | 0.003 | 14.2012 | 27.0961 | 27.0972 | -0.0011 | False |
| bungeenerf | bilbao | 0.002 | 13.7518 | 28.1685 | 28.1633 | +0.0052 | False |
| bungeenerf | bilbao | 0.003 | 10.9166 | 28.1635 | 28.1756 | -0.0121 | False |
| bungeenerf | hollywood | 0.002 | 14.6505 | 24.8551 | 24.8561 | -0.0010 | False |
| bungeenerf | hollywood | 0.003 | 12.0985 | 24.6320 | 24.6405 | -0.0085 | False |
| bungeenerf | pompidou | 0.002 | 15.4852 | 25.8488 | 25.8544 | -0.0056 | False |
| bungeenerf | pompidou | 0.003 | 12.6232 | 25.6096 | 25.6098 | -0.0002 | False |
| bungeenerf | quebec | 0.002 | 12.4214 | 30.2755 | 30.2861 | -0.0106 | False |
| bungeenerf | quebec | 0.003 | 10.1121 | 29.9962 | 30.0011 | -0.0049 | False |
| bungeenerf | rome | 0.002 | 15.5934 | 26.7501 | 26.7366 | +0.0135 | **True** |
| bungeenerf | rome | 0.003 | 12.7205 | 26.4326 | 26.4557 | -0.0231 | False |

**失敗ジョブ：なし（42/42成功）。**

**PSNR差が±0.06dBを超えたジョブ：なし**（最大は`bungeenerf/rome/0.003`の-0.0231dBと`nf/mic/0.002`の
-0.0247dB）。全て復号後の描画による正常な差の範囲内で、チェックポイント取り違えを疑う根拠はない。

**`gpu_shared: true`の5点**（nf/ficus/0.003, nf/materials/0.002, nf/materials/0.003, nf/mic/0.003,
bungeenerf/rome/0.002）：実行中に別セッションのプロセスがGPUを使用していた時間帯と重なったもの。サイズ・PSNR
は使用可能（上記の通りいずれも期待値と整合）だが、念のため記録している。該当時間帯、ランナー自体は仕様どおり
「GPU使用中は待機」するため、これら5点は厳密な排他実行ではなかった可能性がある点に留意。

## ファイル
- `jobs_remote.json`：42ジョブの一覧（上記のとおり、BungeeNeRFの12点には`old_code: true`と
  `extra`（hidden_mult指定）を含む）
- `remote/*.json` / `remote/*.log`：各ジョブの生出力とログ
- `comparison_table.json`：上表のもとになった比較データ
- `batch_run.log`：ランナー全体のログ（GPU待機の記録を含む）
- `report_ja.md`：本報告書
