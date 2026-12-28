# アブレーション用フルモデル（ON）再学習・BD-Rate再計算 完了報告

## 1. garden（Mip-NeRF 360）: 新ONの5λ結果

| λ | PSNR (dB) | transmission_MB |
|---|---|---|
| 0.001 | 27.539 | 21.522 |
| 0.002 | 27.370 | 15.957 |
| 0.003 | 27.237 | 12.429 |
| 0.004 | 27.006 | 10.308 |
| 0.005 | 27.033 | 9.373 |

OFF構成（levelgate_OFF等）の同λでのPSNRも27.1〜27.5dB台で整合しており、発散（NaN/異常値）は確認されませんでした。

lego側の新ON5λ結果は前回すでに報告済みです（λ=0.001: 35.823dB / 1.304MB 〜 λ=0.005: 33.434dB / 0.623MB）。

## 2. garden: BD-Rate（旧ON基準 → 新ON基準）

旧ONは λ=0.003 の1点のみだったため、旧基準では全構成「計算不能」でした。新ONは5λそろったため、今回すべて計算可能になりました。

| 構成 | 旧ON基準 | 新ON基準 |
|---|---|---|
| levelgate_OFF | 計算不能（ON 1点のみ） | **-1.39%** |
| causal_knn_OFF | 計算不能 | **+5.73%** |
| context_OFF | 計算不能 | **+4.95%** |
| anchor_cond_norm_OFF | 計算不能 | **-1.50%** |
| reno_OFF | 計算不能 | **-0.30%** |

garden側は「符号が反転した」という意味での比較対象（旧値）が存在しないため、すべて新規算出という扱いになります。

## 3. lego: BD-Rate（旧ON基準 → 新ON基準、再掲）

| 構成 | 旧ON基準 | 新ON基準 | 符号反転 |
|---|---|---|---|
| levelgate_OFF | -1.58% | -1.15% | なし |
| causal_knn_OFF | +4.29% | +5.23% | なし |
| context_OFF | +5.16% | +6.15% | なし |
| anchor_cond_norm_OFF | +1.11% | +1.89% | なし |
| reno_OFF | +2.46% | +3.14% | なし |

lego側は符号反転なし。全構成とも旧基準より新基準の方がBD-Rateの絶対値がやや大きくなる方向（+0.4〜+1ポイント程度）にシフトしました。

## 4. garden/lego間の符号の違い（参考）

旧ONでは比較不能だったため見えていませんでしたが、新ON基準で揃えると garden と lego で符号が異なる構成があります：
- `anchor_cond_norm_OFF`: lego +1.89%（OFFの方が悪い）/ garden -1.50%（OFFの方が良い）
- `reno_OFF`: lego +3.14%（OFFの方が悪い）/ garden -0.30%（OFFの方が良い）

これは「旧ON→新ONでの符号反転」ではなく、garden/lego という異なるシーン間での符号の違いです。garden側のPSNRオーバーラップ幅（0.41〜0.51dB）はlego側（2.3dB前後）よりかなり狭く、BD-Rateの絶対値自体も小さい（garden: -1.5〜+5.7%、lego: +1.9〜+6.2%）ため、garden側の符号はより小さなノイズでも反転しやすい状態である点には留意してください。

## 5. 学習中に発生した問題と対処

- lego 5λ：全ジョブ正常完了（NaN再試行なし、または既存の再試行機構内で解消）。
- garden 5λ：学習を2GPU並列化する過程で、GPU1側のスクリプトが「GPU0が既に正常完了させたλ=0.002」に気づかず重複して再学習を開始してしまいました。GPU0側の結果（PSNR=27.370、チェックポイント・ビットストリームとも完全）に実害がないことを確認した上で、GPU1側の重複プロセスを停止しています。最終的な5λの結果はすべてGPU0側の一本の学習から得られたものです。
- NaNロスで打ち切られた学習は既存の再試行機構（最大5回）で全て解消し、最終的に5λ×2シーン＝10ジョブすべて `rc=0 killed_for_nan=False` で完了しました。

## 6. スキップした項目

`on_vs_hacpp_official_3scenes.json`（新ONのHAC++公式実装に対するシーン別BD-Rate）は、ユーザーの選択により今回は作成していません（対応する5λ・同一パイプラインでの公式比較データが存在しないため）。

## 7. 変更したファイル

- `run_ablation_on_retrain_2026-12.py`（新規、学習・評価バッチスクリプト。`ONLY_LAMBDAS`フィルタを追加）
- `paper/scripts/gather_ablation_extra_metrics.py`（garden の `on_dir` を新ONの出力先に変更）
- `paper/scripts/plot_fig_ablation_garden.py`（ON単一マーカー表示から、legoと同じ5点カーブ＋BD-Rate凡例表示に変更）
- `paper/results/ablation_extra_2026-12/garden_ablation_raw_metrics.json` / `garden_bd_rate_vs_ON.json`（更新）
- `paper/results/ablation_extra_2026-12/lego_ablation_raw_metrics.json` / `lego_bd_rate_vs_ON.json`（更新、前回報告済み）
- `paper/figures/fig_ablation_garden.pdf` / `paper/results/ablation_extra_2026-12/fig_ablation_garden.png`（再生成）
- `paper/results/ablation_extra_2026-12/command_comparison_precheck_ON_retrain.md`（事前チェック資料、前回作成済み）

`.tex` ファイルは編集していません。
