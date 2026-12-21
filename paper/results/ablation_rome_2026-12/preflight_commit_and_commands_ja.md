# rome アブレーション: コミット確認 & ON vs context_OFF コマンド比較（λ=0.003）

## コミットの確認
依頼2（BungeeNeRF/Mip-NeRF360再学習）を開始した時点のHEAD: `b53ddf6`
（`Count anchor_cond_norm size by default, with an opt-out flag`）

今回のアブレーション開始時点のHEAD: `7a3fce6`
（`Fill Deep Blending CARL-GS panels in the qualitative figure (official HAC++ baseline)`）

`git diff --stat b53ddf6..7a3fce6 -- train.py eval_quant_variant.py scene/ arguments/ utils/` は
**差分なし**（間の3コミットは論文draft・定性比較画像の追加のみで、学習・評価コードは一切
変更されていない）。したがって依頼2と今回のアブレーションは、学習・評価の挙動に関して
完全に同じコードで実行されている。以降の学習は現在のHEAD(`7a3fce6`)で行う。

## ON と context_OFF のλ=0.003学習コマンド比較

ON（依頼2のrome、再利用。出力先は依頼2と同じ
`outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_0.003`）:
```
CUDA_VISIBLE_DEVICES=<gpu> /opt/conda/envs/HAC_env_pytorch2/bin/python train.py \
  -s /workspace/data/bungeenerf/rome --eval \
  --lod 30 --voxel_size 0.0 --update_init_factor 128 \
  --iterations 30000 -m outputs/experiments/carl_retrain_bungee_mip360_2026-12/bungeenerf/rome/lambda_0.003 \
  --lmbda 0.003 --mask_lr_final 0.00030000000000000003 --seed 42 \
  --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 \
  --anchor_rate_weight 1.0 \
  > <out_dir>/training.log 2>&1
```

context_OFF（新規、出力先
`outputs/experiments/ablation_rome_2026-12/context_OFF/lambda_0.003`）:
```
CUDA_VISIBLE_DEVICES=<gpu> /opt/conda/envs/HAC_env_pytorch2/bin/python train.py \
  -s /workspace/data/bungeenerf/rome --eval \
  --lod 30 --voxel_size 0.0 --update_init_factor 128 \
  --iterations 30000 -m outputs/experiments/ablation_rome_2026-12/context_OFF/lambda_0.003 \
  --lmbda 0.003 --mask_lr_final 0.00030000000000000003 --seed 42 \
  --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 \
  --anchor_rate_weight 1.0 \
  --no_use_causal_knn --no_use_anchor_cond_norm \
  > <out_dir>/training.log 2>&1
```

**差分は `-m`（出力先）と `--no_use_causal_knn --no_use_anchor_cond_norm` の付加のみ**。
データセット固有設定（voxel_size, lod, update_init_factor, mask_lr_final）・CARL-GS共通設定
（causal_knn_K, causal_knn_hidden_mult, mlp_grid_hidden_mult, anchor_rate_weight, seed）は
依頼2と完全に一致している。

## 評価コマンド（int8_noacn、OFF構成共通）
```
CUDA_VISIBLE_DEVICES=<gpu> /opt/conda/envs/HAC_env_pytorch2/bin/python eval_quant_variant.py \
  -s /workspace/data/bungeenerf/rome --eval \
  --lod 30 --voxel_size 0.0 --update_init_factor 128 \
  --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4 \
  --exclude_anchor_cond_norm_size <ablation flags> \
  -m <out_dir> --iteration 30000 --variant int8 \
  --out_json <out_dir>/quant_eval_int8_noacn.json
```
ONのみ、依頼2の規約に合わせてfp32/int8 × noacn/通常の4通りを評価する
（データの一貫性のため）。

## 既知の問題: 学習序盤での散発的なNaN損失（非決定的、構造的バグではない）
GPU1でcausal_knn_OFF(λ=0.003)を開始した際、iteration=3前後で "Non-finite gradient norm (nan)"
警告が出た後、以降iteration 4600まで損失が一度もnanから回復しないまま進み続ける事象が2回
連続で発生した。切り分けのため、全く同一のコマンド・seed・環境変数で単独実行（GPU1を専有、
出力先を変えて計5回）を行ったところ、すべて正常に学習できた（1回は実運用と同じ出力先・
subprocess.call経由でも再現せず）。したがってこれは`--no_use_causal_knn`固有の構造的バグ
ではなく、CUDAカーネルレベルの非決定性（atomic演算の順序などseedで制御できない要因）に
起因する散発的な事象と判断した。一度nanに落ちるとAdamのモーメント推定自体が汚染され
二度と回復しない（train.py自身の "skipped optimizer step and zeroed N non-finite entries"
という復帰処理では実際には復帰できていない）ため、`run_ablation_rome.py`に以下の対策を追加:
- 学習ログを15秒間隔でポーリングし、1500iteration超えてなお直近10件のLossがすべてnanなら
  その時点でプロセスを早期kill（満iteration待たず、無駄なGPU時間を削減）
- 同一コマンド・同一seedで最大5回まで自動リトライ（リトライ発生は
  `paper/results/ablation_rome_2026-12/nan_retries_gpu{N}.jsonl`に記録）
この事象はON（causal_knn有効）では一度も観測されていない。再現頻度・影響範囲は不明なため、
最終報告ではnan_retries_gpu*.jsonlの内容を集計し、どのconfig/λで何回発生したかを明記する。

**追記**: 上記の早期kill機構には実装バグがあり（"Loss="出現回数をiteration数と誤認；tqdmは
約50〜100 iterationに1回しかLoss=を出力しないため閾値1500に実質到達不可能）、GPU1の
causal_knn_OFF(λ=0.003)が**iteration 10027**付近でNaNに陥ったまま16700+まで気づかれずに
進み続けていた（手動で発見・kill）。iteration 10000は`gaussian_renderer/__init__.py`の
`if step > 10000:` 分岐（causal_knn/anchor_cond_norm条件付けを使った本格的なentropy推定が
初めて有効になる箇所）の直後であり、最初の失敗（iteration 3）とは発生タイミングが異なる。
したがって「CUDAカーネルの非決定性のみ」という上記の結論は暫定的であり、
`--no_use_causal_knn`時のiteration>10000以降の経路（Q_feat_adj/Q_scaling_adj等の計算）に
構造的な脆弱性がある可能性も残る。閾値バグ自体は修正済み（"N/30000"からiteration数を
正しく解析するように変更）。今後も同じ箇所（iteration 10000前後）でNaNが再発するか注視し、
再発するようなら構造的バグとして扱う。

**さらに追記**: 閾値バグ修正後、causal_knn_OFF(λ=0.003)のattempt 1は**iteration 12793**
付近でNaNに陥り、早期kill機構が正しく動作して23.5分で打ち切り、attempt 2へ自動リトライした
（ログ: `[nan_bailout] detected persistent nan loss at iteration 13200`、記録:
`nan_retries_gpu1.jsonl`）。これまで観測したNaN発生iterationはiteration 3, 10027, 12793と
ばらついており、特定のiteration境界に固定されていない。したがって「iteration 10000の分岐が
原因」という上記の仮説は支持されず、CUDAカーネルレベルの非決定性（もしくは量子化ノイズの
`torch.empty_like(...).uniform_(...)`呼び出しのタイミング依存性）による散発的事象という
最初の解釈に戻す。早期kill+自動リトライ機構は正常に機能しており、これ以降は手動介入せず
自動リトライに任せる。

**重要な訂正**: GPU0のドライバ(タスクb4drlbozd)は17:34起動のまま一度も再起動しておらず、
バグ修正（18:32のGPU1再起動時に適用）を反映していなかった。そのためON(λ=0.005)が
iteration 17137付近からNaNに陥った際、旧バグ版の早期kill機構が機能せず、手動で発見・
停止（タスク停止→停止中ジョブのディレクトリ削除→修正版で再起動）することになった。
ON(λ=0.003/0.001)の既完了ジョブはこの間影響を受けておらず(quant_eval_int8_noacn.json
確認済み)、スキップ機構により正しく再開された。**重要な事実**: NaN事象はcausal_knn_OFF
だけでなくON(フル機能)でも発生した。したがって「causal_knn_OFFが構造的に不安定」という
仮説は裏付けられず、このromeシーンのこの学習パイプライン全体に内在する非決定的な
NaN事象（頻度は構成・λによらずある程度共通）という解釈が最も妥当である。最終報告では
全構成・全λでのNaNリトライ回数を集計し、config間で頻度に有意差があるかどうかを確認する。

## 実行計画
- GPU0: ON(rome, 5λ, 依頼2のパスへ) → context_OFF(5λ) → levelgate_OFF(5λ)
- GPU1: causal_knn_OFF(5λ) → anchor_cond_norm_OFF(5λ)
各GPU内のλ順は 0.003 → 0.001 → 0.005 → 0.002 → 0.004。
ONをGPU0で先に片付けてからGPU0側のアブレーションに進む一方、GPU1は独立に並行して
causal_knn_OFF/anchor_cond_norm_OFFを進める（GPUが別なのでONの完了を待つ必要がない）。
BD-Rate計算などの集計・報告は、ON・OFF全構成が揃うまで行わない。
