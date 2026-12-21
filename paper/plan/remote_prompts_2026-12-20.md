# 別 PC への依頼文（2026-12-20）

## 依頼1：BungeeNeRF の amsterdam、λ=0.002/0.003 の確認

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）の CARL-GS チェックポイントについて、確認と、足りない場合だけ評価をお願いします。学習のやり直し、論文(.tex)の編集、既存ファイルの上書きはしないでください。新しいファイルは paper/results/remote_recheck_2026-12/amsterdam_mid/ に作り、作業が終わったらコミットして push してください。結果は日本語で報告してください。

## 背景
論文の表 tab:hacplus-baseline-bungee-mip（BungeeNeRF の CARL-GS、FP32、6シーン平均）には λ=0.002/0.003 の値があります（0.002：PSNR 27.196・14.887 MB、0.003：PSNR 26.990・12.030 MB）。そのため、amsterdam のこの2点も、どこかで学習・評価されているはずです。ところが別の PC の outputs/experiments/shrunk_causalknn_bungee_mip360_midlambda/bungeenerf/amsterdam/ では、λ0.002 には quant_eval が、λ0.003 には point_cloud.ply もありません。

## タスク
1. この PC で、bungeenerf/amsterdam の λ=0.002 と 0.003 の CARL-GS の学習結果を探してください（outputs/ 以下の全体、results.json、training.log、quant_eval*.json）。見つかったディレクトリごとに、次を記録してください。
   - point_cloud/iteration_30000/point_cloud.ply・checkpoint.pth・bitstreams/xyz_gpcc.npz・reno_adapted.pt があるか
   - quant_eval_int8*.json の total_size_MB・psnr・estimate_final_bits_log
   - 学習ログ（Namespace）の causal_knn_K・causal_knn_hidden_mult・mlp_grid_hidden_mult・voxel_size・seed
   - checkpoint.pth の causal_knn.correction.0.weight の形状（入力次元が 192 か 194 か）と、gate.weight キーがあるか
2. 上の表の6シーン平均を再現できるか確認してください。5シーン（bilbao・hollywood・pompidou・quebec・rome）の値と合わせて、平均が論文の値と一致するかを見ます。
3. ply と checkpoint はあるのに quant_eval_int8 がない場合は、INT8 の評価だけを実行してください（AnchorCondNorm のサイズは除外する）。入力次元が 192 の旧版チェックポイントは、`git archive f0610df^ | tar -x -C <作業用ディレクトリ>` で旧コードを展開し、そのコードで実行してください。評価のオプションは、同じシーンの λ0.004 を評価したときのものに合わせてください。
4. 伝送サイズ（新）を次の式で計算してください。
   新サイズ = INT8 の total_size_MB（AnchorCondNorm を除外したもの）− estimate_final_bits_log の anchor の値 + xyz_gpcc.npz のファイルサイズ（バイト ÷ 1048576）
   BungeeNeRF は voxel_size=0 で学習されているため、anchor の値は 0.0001 MB になっている可能性が高いです。そうなっていれば明記してください。

## 報告してほしいこと
1. 見つかったディレクトリと、各ファイルの有無の表
2. λ0.002/0.003 の amsterdam の旧サイズ・新サイズ・psnr、および6シーン平均（旧・新）
3. 見つからなかった場合は、探した場所と、論文の6シーン平均の値の出どころとして考えられるもの
4. 作成したファイルの一覧
```

## 依頼2：BungeeNeRF・Mip-NeRF360 の、現行コードでの再学習

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、BungeeNeRF と Mip-NeRF360 の CARL-GS を、現行のコードで学習し直してください。論文(.tex)の編集と、既存の出力ディレクトリの上書き・削除はしないでください。結果は日本語で報告し、結果のファイル（チェックポイント本体は除く）をコミットして push してください。

## 背景
棚卸しの結果、DB と NeRF Synthetic のチェックポイントは現行版（causal_knn の入力194次元、距離ゲートあり）でした。一方、BungeeNeRF と Mip-NeRF360（outputs/experiments/shrunk_causalknn_bungee_mip360_2026-10-15_07-09-07 など）は、コミット f0610df より前の旧版（入力192次元、ゲートなし）でした。全データセットを同じ版に揃えるため、この2つのデータセットを学習し直します。

## 対象
- BungeeNeRF 6シーン（amsterdam, bilbao, hollywood, pompidou, quebec, rome）
- Mip-NeRF360 7シーン（bicycle, bonsai, counter, garden, kitchen, room, stump。flower と treehill は除く）
- λ = 0.001, 0.002, 0.003, 0.004, 0.005
- 合計 65 回の学習

## 設定
- コード：現在の HEAD。始める前に `git log -1` のハッシュを記録し、git status がきれいな状態で始めてください。
- CARL-GS 側の設定は、DB・NeRF Synthetic の正式な実行（outputs/experiments/carl_full_mid3_4scenes など）と揃えてください：causal_knn_K=8、causal_knn_hidden_mult=2、mlp_grid_hidden_mult=4、anchor_rate_weight=1.0、seed=42、RENO 有効、その他のフラグも同じにする。
- データセットに固有の設定は、旧版の BungeeNeRF・Mip-NeRF360 の学習ログ（Namespace）から引き継いでください（voxel_size、lod、update_init_factor、resolution、反復回数、データのパスなど）。BungeeNeRF は旧版と同じく voxel_size=0 のままにしてください。
- 始める前に、1シーン（例：mipnerf360/room、λ0.003）について、旧版と新版の学習コマンドを並べて報告ファイルに書き、意図しない違いがないことを確認してください。
- 出力先：outputs/experiments/carl_retrain_bungee_mip360_2026-12/<bungeenerf|mipnerf360>/<scene>/lambda_<λ>/
- 実行の順番：まず全シーンの λ=0.003、次に 0.001 と 0.005、最後に 0.002 と 0.004。途中で止まった場合でも、データセット平均を出せる λ が先にそろうようにするためです。

## 学習後の評価（各チェックポイント）
1. eval_quant_variant.py で INT8 を評価する（--variant int8 --exclude_anchor_cond_norm_size、出力は quant_eval_int8_noacn.json）。
2. bitstreams/xyz_gpcc.npz（微調整後の RENO で符号化した位置情報）のサイズと、reno_adapted.pt があるかを記録する。
3. 伝送サイズ = INT8 の total_size_MB − estimate_final_bits_log の anchor の値 + xyz_gpcc.npz のサイズ（バイト ÷ 1048576）
4. checkpoint.pth の causal_knn.correction.0.weight の入力次元が 194 で、gate.weight があることを確認する。
5. λ=0.003 の全13シーンについて、paper/results/measure_entropy_calibration.py を実行する（--repo carl --repo_dir <リポジトリ> --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4）。出力先は paper/results/carl_retrain_bungee_mip360_2026-12/entropy_calibration/carl_<bungee|mip>_<scene>.json

## 報告してほしいこと（paper/results/carl_retrain_bungee_mip360_2026-12/ に保存）
1. 使ったコミットのハッシュと、旧版・新版の学習コマンドの比較
2. シーン × λ の表：psnr・ssim・lpips、INT8 の total_size_MB、推定の anchor の値、npz のサイズ、伝送サイズ、入力次元と gate の有無
3. データセットごと・λ ごとの平均（伝送サイズ、psnr）と、旧版の値（paper/results/remote_recheck_2026-12/task1_sizes.csv と同じ数え方）との差
4. λ=0.003 のエントロピー測定の要約（feat・scaling・offsets の bits_per_element・z_std・kl_pit_vs_uniform_nats と、all_attrs.bits_per_anchor）
5. 失敗した実行・λ に対して単調にならなかった点と、その理由の推測
6. 作成したファイルの一覧
```

---

# 依頼3：Deep Blending の CARL-GS のテスト画像を git で共有する（定性比較の図用）

```
論文の定性比較の図で、基準を公式 HAC++ にそろえました。Deep Blending の CARL-GS の正式なチェックポイント（λ=0.001）はこの PC にしかないので、テスト視点のレンダリング画像を git で共有してください。再学習は不要です。

## 対象
- outputs/experiments/carl_full_mid3_4scenes/db/drjohnson/lambda_0.001
- outputs/experiments/carl_full_mid3_4scenes/db/playroom/lambda_0.001
（パスが違う場合は、paper/results/remote_recheck_2026-12/task1_sizes.csv の λ0.001 の行と同じチェックポイントを使ってください。PSNR は drjohnson 29.776、playroom 31.031 のはずです）

## 手順
1. 各チェックポイントの test/ours_30000/renders と test/ours_30000/gt に PNG（drjohnson 33枚、playroom 29枚）が残っているかを確認する。
2. 残っていなければ、学習時と同じ設定（cfg_args と outputs.log の Namespace）でテスト視点を描き直す。復号後のモデル（decoded_version=True、bitstreams の x_bound_min/max を使う）を描いてください。
3. 描いた画像の視点ごとの PSNR が per_view.json の値と一致すること（差が 0.001 dB 未満）を確認する。
4. 次の場所にコピーして commit・push する：
   paper/results/qualitative_renders/db_drjohnson_high/{renders,gt}/00000.png …
   paper/results/qualitative_renders/db_playroom_high/{renders,gt}/00000.png …
   （ファイル名は 5桁のゼロ埋め。合計で約 45MB の見込み）
5. 同じフォルダに per_view.json をコピーし、README.txt に元のチェックポイントのパス、使ったコミット、描き直したかどうか、PSNR の照合結果を書く。

## 報告してほしいこと
- push したコミットのハッシュ
- 2シーンそれぞれの枚数、平均 PSNR、per_view.json との最大差
```

---

# 依頼4：符号化・復号時間とレンダリング FPS を、GPU を占有した状態で測る（表7用）

```
論文の表7（符号化・復号時間と FPS）を5データセットに広げます。学習ログの時間は GPU を共有していた時期のもので使えないため、GPU をほかの処理と共有しない状態で測り直してください。手元の PC では、TT の CARL-GS と全データセットの公式 HAC++ を同じスクリプトで測ります。

## 準備
1. git pull して、次のファイルがあることを確認する：
   - paper/scripts/measure_codec_timing.py（1つのチェックポイントを測る）
   - paper/scripts/run_codec_timing_batch.py（一覧を順に測る。GPU にほかのプロセスがある間は待つ）
   - paper/results/codec_timing_jobs_remote.json（測るチェックポイント 46件：DB・NF・BungeeNeRF・Mip-NeRF360 の λ=0.001 と 0.005。DB の 0.005 は seed45check の実行）
2. BungeeNeRF・Mip-NeRF360 のチェックポイントは距離ゲート導入前のコード（causal_knn の入力 192次元）で学習しているので、そのコードを別の場所に展開する：
   git worktree add ../hac_pre_f0610df f0610df^
   （job の old_code が true のものは、このコードで読み込みます）
3. 各チェックポイントに reno_adapted.pt と bitstreams/x_bound_min.pkl・x_bound_max.pkl があることを確認する（無いものは一覧にして報告）。
4. 計測中は、ほかの学習・評価・描画など GPU を使う処理をすべて止める。nvidia-smi で使用率がほぼ 0% であることを確認してから始める。

## 実行
python paper/scripts/run_codec_timing_batch.py \
  --jobs paper/results/codec_timing_jobs_remote.json \
  --root <リポジトリの場所（hac_outputs/ や outputs/ の親）> \
  --out_dir paper/results/codec_timing_2026-12/remote \
  --old_repo_dir <上で作った ../hac_pre_f0610df の絶対パス> \
  --repeats 4

- 各チェックポイントで「符号化 → 復号 → テスト視点の描画」を4回繰り返し、1回目を慣らしとして除いた中央値を記録します。符号化結果は一時ディレクトリに書き出すので、チェックポイントは変更されません。
- CARL-GS は INT8 量子化・微調整後の RENO（reno_adapted.pt）で、論文の伝送サイズと同じ条件です。
- 途中で止まっても、もう一度同じコマンドを実行すれば続きから測ります。

## 確認してほしいこと
- 各結果 JSON の median.psnr が、codec_timing_jobs_remote.json の psnr と 0.01 dB 以内で一致すること
- median.enc_log_total_MB が paper_size_MB と数%以内であること（実際の符号化と推定値の差なので、わずかなずれは問題ありません）
- gpu_shared が false であること（true のものは、ほかの処理を止めて JSON を消し、測り直す）

## 報告してほしいこと（paper/results/codec_timing_2026-12/remote/ に入れて commit・push）
1. GPU の型番（nvidia-smi の Name）、ドライバと CUDA のバージョン、CPU の型番
   ※ 手元の PC は NVIDIA GeForce RTX 4070 Ti SUPER です。型番が違う場合は必ず明記してください。
2. 各ジョブの結果 JSON とログ
3. データセットごと・λ ごとの平均（符号化時間・復号時間・FPS・PSNR）の表
4. 失敗したジョブ、PSNR やサイズが一致しなかったジョブとその理由の推測
5. 可能であれば：この PC に公式 HAC++（HAC-plus-origin）の DB・NF・BungeeNeRF・Mip-NeRF360 のチェックポイントがあるかどうか（あれば、同じ GPU で両手法を比べられるので、パスを報告してください）
```

---

# 依頼5：BungeeNeRF rome でのアブレーション（5点のλ）

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、BungeeNeRF の rome シーンについて、CARL-GS の構成要素を1つずつ外したアブレーションを、5点のλで学習・評価してください。論文(.tex)の編集と、既存の出力ディレクトリの上書き・削除はしないでください。結果は日本語で報告し、結果のファイル（チェックポイント本体は除く）をコミットして push してください。

## 背景
これまでのアブレーションは Tanks and Temples の truck・train で行いましたが、λを変えても PSNR が 0.2〜0.3 dB しか動かず、構成ごとの差を BD-Rate で示せませんでした。rome は CARL-GS の5点のλで PSNR が 1.31 dB 動き、λ に対して単調なので、ここで改めて比べます。

## 前提（依頼2との関係）
- ON（CARL-GS 全体）は、依頼2の rome の5点（outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_<λ>/）をそのまま使います。
- 依頼2の rome がまだ終わっていなければ、先に rome の ON の5点を依頼2の設定で済ませてから、このアブレーションに進んでください。
- コード・環境・データセット固有の設定は、依頼2とまったく同じにしてください（同じコミット、voxel_size=0、lod=30、update_init_factor=128、mask_lr_final=0.0001×λ/0.001、iterations 30000、causal_knn_K=8、causal_knn_hidden_mult=2、mlp_grid_hidden_mult=4、anchor_rate_weight=1.0、seed=42、RENO 有効）。違いは下の「外すフラグ」だけにします。始める前に `git log -1` のハッシュを記録し、依頼2と同じであることを確認してください。違う場合は、どのコミットで依頼2を回したかを報告ファイルに書き、依頼2と同じコミットに合わせてください。

## 構成（各5点のλ = 0.001, 0.002, 0.003, 0.004, 0.005）
| 名前 | 外すフラグ（train.py と eval_quant_variant.py の両方に付ける） |
|---|---|
| context_OFF | --no_use_causal_knn --no_use_anchor_cond_norm |
| causal_knn_OFF | --no_use_causal_knn |
| levelgate_OFF | --no_use_level_gate |
| anchor_cond_norm_OFF | --no_use_anchor_cond_norm |

- 合計 20 回の学習。
- 実行の順番：context_OFF → causal_knn_OFF → levelgate_OFF → anchor_cond_norm_OFF。各構成の中では λ=0.003 → 0.001 → 0.005 → 0.002 → 0.004 の順。途中で止まっても、重要な構成からそろうようにするためです。
- 出力先：outputs/experiments/ablation_rome_2026-12/<構成名>/lambda_<λ>/
- 参考：構成とフラグの組み合わせは run_ablation_sweep_train.py と run_context_split_sweep_train.py（train シーン用）と同じです。データセット固有の部分だけ BungeeNeRF 用に置き換えてください。

## 学習後の評価（各チェックポイント。依頼2と同じ手順）
1. eval_quant_variant.py で INT8 を評価する（--variant int8 --exclude_anchor_cond_norm_size、構成のフラグも付ける。出力は quant_eval_int8_noacn.json）。
2. bitstreams/xyz_gpcc.npz のサイズと、reno_adapted.pt があるかを記録する。
3. 伝送サイズ = INT8 の total_size_MB − estimate_final_bits_log の anchor の値 + xyz_gpcc.npz のサイズ（バイト ÷ 1048576）
4. causal_knn を有効にしている構成では、checkpoint.pth の causal_knn.correction.0.weight の入力次元が 194 で、gate.weight があることを確認する。

## BD-Rate の計算
- 各 OFF 構成について、ON（依頼2の rome の5点）を基準とした BD-Rate を、paper/results/compute_bd_rate_carlgs_vs_all.py の pareto・strict・bd_rate 関数（PCHIP）で計算してください。点は (伝送サイズ MB, PSNR) です。
- PSNR の共通区間の幅（dB）も一緒に記録してください。
- 参考として、HAC++ を基準とした BungeeNeRF rome 単独の値は不要です（ON と OFF の比較だけで十分です）。

## 追加の分析（学習後、λ=0.003 の ON と context_OFF で実行）
先に `git pull` して、paper/results/ の分析スクリプトを最新にしてください。
1. `python paper/results/measure_local_info_residual.py --repo carl --repo_dir <リポジトリ> --model_path <ONのλ0.003> --out_json paper/results/ablation_rome_2026-12/local_info/carl_on.json`
2. 同じスクリプトを context_OFF の λ0.003 に対して `--context_off` を付けて実行（出力 carl_context_off.json）
3. `python paper/results/measure_causal_ctx_intervention.py --repo_dir <リポジトリ> --model_path <ONのλ0.003> --out_json paper/results/ablation_rome_2026-12/causal_ctx_intervention/carl_on.json`
どのスクリプトも、RENO の事前学習モデルの場所が <リポジトリ>/submodules/reno/model/Ford/ckpt.pt と違う場合は `--reno_ckpt <パス>` で指定してください。
報告には、ON と context_OFF の残存率（all_knn.retained と by_rank の1位・8位）と、入れ替えの fixed_symbols_MB.feat_vs_true_pct を表にして含めてください。

## 報告してほしいこと（paper/results/ablation_rome_2026-12/ に保存）
1. 使ったコミットのハッシュと、依頼2の rome の ON と同じ設定であることの確認（ON と context_OFF の λ0.003 の学習コマンドを並べて書く）
2. 構成 × λ の表：psnr・ssim・lpips、INT8 の total_size_MB、推定の anchor の値、npz のサイズ、伝送サイズ、入力次元と gate の有無
3. ON 基準の BD-Rate と PSNR の共通区間（構成ごと）。points.json として (MB, PSNR) の点も保存
4. 学習時間（構成 × λ）
5. 失敗した実行・λ に対して単調にならなかった点と、その理由の推測
6. 作成したファイルの一覧
```

---

# 依頼6：Deep Blending・NeRF Synthetic（と再学習後の BungeeNeRF・Mip-NeRF360）の局所情報の分析

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、学習済みの CARL-GS チェックポイントに対して、局所情報の獲得と予測の鋭さを調べる3つの分析スクリプトを実行してください。学習は不要です。論文(.tex)の編集と、既存の出力ディレクトリの上書き・削除はしないでください。結果は日本語で報告し、結果のファイルをコミットして push してください。

## 背景
論文の付録に、HAC++ と CARL-GS について「隣接するアンカーで共有される情報のうち、予測残差に残る割合（残存率）」と「CARL-GS の近傍の文脈を別のアンカーのものに入れ替えたときの符号長の増加」を載せました。この PC には Deep Blending・NeRF Synthetic の CARL-GS の正式なチェックポイントがないため、そちらで実行してほしいです。HAC++ 側はこちらで測ります。

## 準備
1. `git pull` して、次のスクリプトがあることを確認する：paper/results/measure_local_info_residual.py、paper/results/measure_causal_ctx_intervention.py、paper/results/measure_sharpness.py
2. 使う環境は HAC_env_pytorch2（measure_entropy_calibration.py と同じ）。
3. RENO の事前学習モデルの場所が <リポジトリ>/submodules/reno/model/Ford/ckpt.pt と違う場合は、両スクリプトに `--reno_ckpt <パス>` を付ける。

## 対象（λ=0.003、予測分布の分析と同じチェックポイント）
- Deep Blending：drjohnson, playroom
- NeRF Synthetic：chair, drums, ficus, hotdog, lego, materials, mic, ship
- チェックポイントは paper/results/remote_recheck_2026-12/entropy_calibration/carl_<db|nf>_<scene>.json の model_path と同じもの（outputs/experiments/carl_full_mid3_4scenes/<db|nerf_synthetic>/<scene>/lambda_0.003）。

## 実行（各シーン）
- `python paper/results/measure_local_info_residual.py --repo carl --repo_dir <リポジトリ> --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --model_path <チェックポイント> --out_json paper/results/local_info_residual/remote/carl_<db|nf>_<scene>.json`
- `python paper/results/measure_causal_ctx_intervention.py --repo_dir <リポジトリ> --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --model_path <チェックポイント> --out_json paper/results/causal_ctx_intervention/remote/carl_<db|nf>_<scene>.json`
- `python paper/results/measure_sharpness.py --repo carl --repo_dir <リポジトリ> --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 --model_path <チェックポイント> --out_json paper/results/sharpness/remote/carl_<db|nf>_<scene>.json`
- GPU のメモリが足りない場合は、環境変数 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True を付けて、他の GPU プロセスがない状態で実行してください。

## 依頼2が終わったら（追加）
依頼2で学習し直した BungeeNeRF 6シーン・Mip-NeRF360 7シーンの λ=0.003 についても、同じ3つのスクリプトを実行してください。出力名は carl_<bg|mip>_<scene>.json（同じ remote/ ディレクトリ）。

## 報告してほしいこと
1. 使ったコミットのハッシュと、各チェックポイントのパス
2. シーンごとの表：all_knn の corr_raw・corr_resid・retained、by_rank の1位と8位の retained、入れ替え（shuffled）と0にした場合（zero_ctx）の fixed_symbols_MB.feat_vs_true_pct と attrs_vs_true_pct、sharpness の median_sd・median_err・median_err_over_sd・bits_per_element
3. 失敗した実行とその理由
```

---

# 依頼7：BungeeNeRF rome での RENO と G-PCC の比較（依頼5のアブレーション表に追加する行）

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、BungeeNeRF の rome シーンについて、アンカー位置の符号化を RENO から G-PCC に置き換えた比較を行ってください。論文(.tex)の編集と、既存の出力ディレクトリの上書き・削除はしないでください。結果は日本語で報告し、結果のファイル（チェックポイント本体は除く）をコミットして push してください。

## 背景
依頼5の rome アブレーション（ON 基準の BD-Rate）を論文の表に載せました。RENO の効果は今のところ truck の λ=0.003 の1点でしか示せていないので、同じ rome・同じ5点のλで「RENO→G-PCC」の行を追加したいです。次の2つを行います。
- A（学習なし）：ON の学習済みチェックポイントのアンカー位置を、そのまま G-PCC と RENO で符号化して、位置の符号長だけを比べる。
- B（学習あり）：RENO を使わずに G-PCC で学習した構成を5点のλで学習し、ON 基準の BD-Rate を出す（依頼5の他の行と同じ形式）。

## 前提
- 先に `git pull` してください。
- ON は依頼2の rome の5点（outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_<λ>/）をそのまま使います。
- コード・設定は依頼5とまったく同じにしてください（依頼5の報告にあるコミット 7a3fce6 と学習・評価コードの差分がないことを `git diff --stat 7a3fce6 -- train.py eval_quant_variant.py scene/ arguments/ utils/` で確認し、報告に書く）。違いは下の「外すフラグ」だけにします。

## A：学習なしの位置符号長の比較（ON の5点のλ）
各チェックポイントについて、gaussian_model.py の符号化と同じ手順（mask_anchor で残したアンカー → round(anchor / voxel_size) → モートン順に並べ替え）で得た整数座標を、次の3通りで符号化してください。
1. G-PCC（utils/gpcc_utils.py の compress_gpcc）
2. RENO・シーンごとに微調整した重み（そのチェックポイントの reno_adapted.pt）
3. RENO・事前学習のままの重み（submodules/reno/model/Ford/ckpt.pt）
それぞれ、gaussian_model.py と同じく np.savez_compressed で保存したファイルのバイト数、アンカー数 N、アンカー1個あたりのビット数（バイト×8÷N）を記録してください。2 のバイト数が、既存の bitstreams/xyz_gpcc.npz（RENO 使用時もこの名前で RENO のビットストリームが入っている）のサイズと一致するかも確認してください。
復号して元の整数座標と完全に一致するか（G-PCC・RENO の両方）も確認してください。

## B：G-PCC で学習した構成（5点のλ = 0.001, 0.002, 0.003, 0.004, 0.005）
| 名前 | 外すフラグ |
|---|---|
| reno_OFF | --no_use_reno --no_train_reno |
- train.py と eval_quant_variant.py の両方に付けてください（eval_quant_variant.py にこのフラグがなければ、その旨を報告し、use_reno を False にして評価する方法を報告ファイルに書いてください）。
- 実行の順番：λ=0.003 → 0.001 → 0.005 → 0.002 → 0.004。
- 出力先：outputs/experiments/ablation_rome_2026-12/reno_OFF/lambda_<λ>/
- 評価と伝送サイズの数え方は依頼5と同じです：
  伝送サイズ = INT8 の total_size_MB − estimate_final_bits_log の anchor の値 + bitstreams/xyz_gpcc.npz のサイズ（バイト ÷ 1048576）
  （use_reno=False のとき estimate_final_bits の anchor の値は固定の仮の値なので、必ず実際の npz のサイズに置き換えてください。）
- 損失が非有限値になった場合の再実行は依頼5と同じ扱いで、回数を記録してください。

## BD-Rate の計算
- reno_OFF について、ON を基準とした BD-Rate と PSNR の共通区間の幅（dB）を、依頼5と同じ関数（paper/results/compute_bd_rate_carlgs_vs_all.py の pareto・strict・bd_rate、PCHIP）で計算し、paper/results/ablation_rome_2026-12/bd_rate_vs_ON.json に reno_OFF の項目として追加してください（既存の項目は変えない）。
- rome_ablation_raw_metrics.json にも reno_OFF の5点（lambda・size_MB・psnr・ssim・lpips）を追加してください（既存の項目は変えない）。

## 報告してほしいこと（paper/results/ablation_rome_2026-12/reno_vs_gpcc/ に保存）
1. 使ったコミットのハッシュと、依頼5と学習・評価コードが同じであることの確認
2. A の表（λ × {G-PCC, RENO 微調整後, RENO 事前学習}）：バイト数・N・ビット/アンカー、npz との一致、復号の一致
3. B の表（λ ごと）：psnr・ssim・lpips、INT8 の total_size_MB、推定の anchor の値、npz のサイズ、伝送サイズ、アンカー数 N
4. B の ON 基準 BD-Rate と PSNR の共通区間、(MB, PSNR) の点
5. 学習時間（λ ごと）と、ON との比較
6. 失敗した実行・λ に対して単調にならなかった点と、その理由の推測
7. 作成したファイルの一覧
```
