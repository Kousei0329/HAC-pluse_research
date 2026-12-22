# 別 PC への依頼文（2026-12-22）

## 依頼2（改訂版）：BungeeNeRF・Mip-NeRF360 の、現行コードでの再学習（残り12シーン）と再学習後の分析

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、BungeeNeRF と Mip-NeRF360 の CARL-GS を現行のコードで学習し直し、学習後の評価と分析まで行ってください。論文(.tex)の編集と、既存の出力ディレクトリの上書き・削除はしないでください。結果は日本語で報告し、結果のファイル（チェックポイント本体は除く）をコミットして push してください。

## 背景
論文の手法の章は、causal_knn に距離ゲートを入れた現行版（入力194次元、gate あり）で説明しています。DB と NeRF Synthetic のチェックポイントは現行版ですが、BungeeNeRF と Mip-NeRF360（outputs/experiments/shrunk_causalknn_bungee_mip360_* など）はコミット f0610df より前の旧版（入力192次元、ゲートなし）です。主結果のすべてを手法の章と同じ版にそろえるため、この2つのデータセットを学習し直します。

rome の5点は、依頼5（アブレーション）の ON として、すでに現行版で学習済みです（outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_<λ>/、手順は paper/results/ablation_rome_2026-12/preflight_commit_and_commands_ja.md）。rome は学習し直さず、そのまま使ってください。

## 対象（新たに学習するもの）
- BungeeNeRF 5シーン（amsterdam, bilbao, hollywood, pompidou, quebec）
- Mip-NeRF360 7シーン（bicycle, bonsai, counter, garden, kitchen, room, stump。flower と treehill は除く）
- λ = 0.001, 0.002, 0.003, 0.004, 0.005
- 合計 60 回の学習（rome の5点を合わせると 65 点）

## 設定
- コード：rome の ON を学習したときと同じコミットを使ってください。preflight_commit_and_commands_ja.md に書いたハッシュと `git log -1` を比べ、違う場合はそのコミットに合わせてください（その後に入った変更が学習に影響しないことが確かな場合だけ、HEAD のままでよいです。その場合は理由を報告ファイルに書いてください）。git status がきれいな状態で始めてください。
- CARL-GS 側の設定は rome の ON とまったく同じにしてください：causal_knn_K=8、causal_knn_hidden_mult=2、mlp_grid_hidden_mult=4、anchor_rate_weight=1.0、seed=42、RENO 有効、その他のフラグも同じ。
- データセットに固有の設定は、旧版の学習ログ（Namespace）から引き継いでください（voxel_size、lod、update_init_factor、resolution、反復回数、mask_lr_final、データのパスなど）。BungeeNeRF は旧版・rome と同じく voxel_size=0 のままにしてください。
- 始める前に、次の2組について学習コマンドを並べて報告ファイルに書き、意図しない違いがないことを確認してください。
  1. BungeeNeRF：rome の ON（λ=0.003）と bilbao（λ=0.003）。違いはシーン名とデータのパスだけのはずです。
  2. Mip-NeRF360：旧版の room（λ=0.003）と新版の room（λ=0.003）。違いはコードの版だけのはずです。
- 出力先：outputs/experiments/carl_retrain_bungee_mip360_2026-12/<bungeenerf|mipnerf360>/<scene>/lambda_<λ>/（rome と同じ場所）
- 実行の順番：まず全シーンの λ=0.003、次に 0.001 と 0.005、最後に 0.002 と 0.004。途中で止まっても、データセット平均を出せる λ が先にそろうようにするためです。
- NaN などで失敗した場合は、依頼5と同じやり方で再試行し、回数と理由を記録してください。

## 学習後の評価（各チェックポイント）
1. eval_quant_variant.py で INT8 を評価する（--variant int8 --exclude_anchor_cond_norm_size、出力は quant_eval_int8_noacn.json）。
   - 注意：BungeeNeRF・Mip-NeRF360 では、load_iteration で読み込むと voxel_size が NaN になる不具合がありました（measure_codec_timing.py と measure_reno_vs_gpcc.py で修正済み。bitstreams/xyz_gpcc.npz に保存した値から復元する）。eval_quant_variant.py と下の分析スクリプトが同じ不具合の影響を受けないかを確認し、影響がある場合は同じやり方で直して、直したことを報告してください。
2. bitstreams/xyz_gpcc.npz（微調整後の RENO で符号化した位置情報）のサイズと、reno_adapted.pt があるかを記録する。
3. 伝送サイズ = INT8 の total_size_MB − estimate_final_bits_log の anchor の値 + xyz_gpcc.npz のサイズ（バイト ÷ 1048576）
4. checkpoint.pth の causal_knn.correction.0.weight の入力次元が 194 で、gate.weight があることを確認する。

## 再学習後の分析（λ=0.003、BungeeNeRF 6シーン（rome を含む）＋ Mip-NeRF360 7シーン ＝ 13シーン）
学習はせず、推論だけで行います。依頼6（DB・NeRF Synthetic）と同じスクリプト・同じオプションで実行してください。
1. paper/results/measure_entropy_calibration.py（--repo carl --repo_dir <リポジトリ> --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4）
   → paper/results/carl_retrain_bungee_mip360_2026-12/entropy_calibration/carl_<bg|mip>_<scene>.json
2. paper/results/measure_local_info_residual.py → paper/results/local_info_residual/retrain/carl_<bg|mip>_<scene>.json
3. paper/results/measure_causal_ctx_intervention.py → paper/results/causal_ctx_intervention/retrain/carl_<bg|mip>_<scene>.json
4. paper/results/measure_sharpness.py → paper/results/sharpness/retrain/carl_<bg|mip>_<scene>.json
- 既存の旧版の結果（paper/results/*/carl_bg_*.json、carl_mip_*.json）は上書きしないでください。新しい結果は retrain/ に置きます。
- amsterdam は旧版では分析の対象外でしたが、今回は含めてください。

## 報告してほしいこと（paper/results/carl_retrain_bungee_mip360_2026-12/ に保存）
1. 使ったコミットのハッシュと、上の2組の学習コマンドの比較
2. シーン × λ の表（rome を含む65点）：psnr・ssim・lpips、INT8 の total_size_MB、推定の anchor の値、npz のサイズ、伝送サイズ、入力次元と gate の有無
3. データセットごと・λ ごとの平均（伝送サイズ、psnr）と、旧版の値（paper/results/remote_recheck_2026-12/task1_sizes.csv と同じ数え方）との差
4. HAC++ 公式実装に対する BD-Rate（paper/results/compute_bd_rate_carlgs_vs_all.py と同じ計算）の、旧版と新版の比較
5. 分析の要約：
   - エントロピー：feat・scaling・offsets の bits_per_element・z_std・kl_pit_vs_uniform_nats と、all_attrs.bits_per_anchor（旧版との差も）
   - 局所情報：8近傍と最近傍の残存率（HAC++ 公式実装は paper/results/local_info_residual/official_<bg|mip>_*.json を使う）、文脈の入れ替え・ゼロ化による符号長の増加
   - 鋭さ：median_sd・median_err・bits_per_element（HAC++ 公式実装との比較）
6. 失敗した実行・λ に対して単調にならなかった点と、その理由の推測
7. 作成したファイルの一覧
```

---
## 依頼8：Deep Blending・NeRF Synthetic の CARL-GS チェックポイントの共有（表7の測り直し用）

```
HAC-plus リポジトリ（/workspace または /root/HAC-pluse_research）で、Deep Blending と NeRF Synthetic の CARL-GS のチェックポイントを、もう一方の PC に渡せる形にまとめてください。学習・評価はしません。既存の出力ディレクトリの変更・削除と、論文(.tex)の編集はしないでください。結果は日本語で報告し、報告ファイルだけをコミットして push してください（チェックポイント本体は git に入れないでください）。

## 背景
表7（符号化・復号時間と FPS）の HAC++ と参考手法は、もう一方の PC（RTX 4070 Ti SUPER）で測っています。DB・NF の CARL-GS の行だけが、GPU を共有していた可能性のある時期の古い計測のままです。また NF の行は FP8 で測っていて、本文の INT8 と食い違っています。そちらの RTX 3090 の値は GPU が違うため HAC++ と比べられないので、チェックポイントを向こうに移して、同じ GPU・同じ手順で測り直します。

## 対象（依頼1の計測と同じチェックポイント）
outputs/experiments/carl_full_mid3_4scenes/ の下の、λ = 0.001 と 0.005 の計20個
- db/{drjohnson, playroom}/lambda_{0.001, 0.005}
- nerf_synthetic/{chair, drums, ficus, hotdog, lego, materials, mic, ship}/lambda_{0.001, 0.005}

## 各チェックポイントから含めるもの（measure_codec_timing.py が読むものだけ）
- cfg_args、outputs.log、cameras.json
- reno_adapted.pt
- bitstreams/ 全体（x_bound_min.pkl、x_bound_max.pkl、xyz_gpcc.npz など）
- point_cloud/ の中の最後の iteration_* ディレクトリだけ（point_cloud.ply、checkpoint.pth など中身すべて）
- 含めないもの：test/（レンダリング画像）、train/、input.ply、それより前の iteration_*
- 上のファイルのどれかが無いチェックポイントがあれば、報告してください。

## 手順
1. 上の20個を、ディレクトリ構成を保ったまま1つにまとめる：
   carl_dbnf_ckpt_2026-12.tar.gz（tar のルートは carl_full_mid3_4scenes/ から始める）
2. 圧縮前後の大きさと、sha256 を記録する。
3. 次のどちらかで渡す（上から順に試す）：
   a. GitHub のリリース（リポジトリは private のまま）：
      gh release create ckpt-dbnf-2026-12 carl_dbnf_ckpt_2026-12.tar.gz --title "CARL-GS DB/NF checkpoints (Table 7 re-timing)" --notes "Not for publication. Checkpoints for re-measuring Table 7 on the RTX 4070 Ti SUPER."
      1ファイルが 2 GiB を超える場合は、split -b 1900M で分けて、分けたファイルをすべてアップロードする。
   b. a ができない場合は、作ったファイルの場所と大きさを報告して止まる（こちらで受け取り方を決めます）。
4. 学習に使ったデータのパス（cfg_args の source_path）を、シーンごとに記録する。

## 報告してほしいこと（paper/results/codec_timing_2026-12/remote/ckpt_share_dbnf_ja.md に書いてコミット・push）
1. 学習に使ったコードのコミットハッシュ（outputs.log・training.log などから分かる範囲で）
2. 各チェックポイントの最後の iteration、含めたファイルの一覧、無かったファイル
3. causal_knn.correction.0.weight の入力次元（194 のはず）と gate.weight の有無
4. 各チェックポイントの source_path
5. tar.gz の大きさと sha256、渡した方法（リリースの URL か、ファイルの場所）
```
