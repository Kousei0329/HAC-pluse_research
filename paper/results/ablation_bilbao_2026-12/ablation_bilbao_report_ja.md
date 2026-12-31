# bilbao コンポーネント・アブレーション 結果レポート

対象シーン: BungeeNeRF/bilbao。ON + 5つのOFF設定（`causal_knn_OFF`, `anchor_cond_norm_OFF`,
`context_OFF`, `levelgate_OFF`, `reno_OFF`）× λ∈{0.001, 0.002, 0.003, 0.004, 0.005} の
計30ジョブ、**全て今回bilbaoで新規に学習**（rome/garden/legoのように既存ONデータの
再利用はしていない）。全30ジョブ、`quant_eval_int8_noacn.json`
（int8量子化・anchor_cond_norm sizeを含めない計測）が揃った時点のデータ。

## 1. シーンごとの指標（bilbao, int8, anchor_cond_norm size除外, transmission_MB）

| config | λ=0.001 | λ=0.002 | λ=0.003 | λ=0.004 | λ=0.005 |
|---|---|---|---|---|---|
| **ON** size(MB)/PSNR | 18.06 / 28.290 | 13.83 / 28.222 | 10.37 / 28.057 | 8.61 / 28.045 | 7.13 / 27.697 |
| **causal_knn_OFF** | 18.83 / 28.276 | 13.07 / 28.201 | 10.78 / 28.019 | 8.37 / 27.691 | 6.93 / 27.543 |
| **anchor_cond_norm_OFF** | 18.29 / 28.259 | 13.30 / 28.143 | 10.38 / 28.090 | 8.63 / 28.078 | 7.41 / 27.760 |
| **context_OFF** | 18.34 / 28.259 | 13.19 / 28.299 | 10.25 / 28.064 | 8.30 / 27.707 | 6.92 / 27.583 |
| **levelgate_OFF** | 19.58 / 28.156 | 13.80 / 28.200 | 11.54 / 27.992 | 9.60 / 27.913 | 8.02 / 27.664 |
| **reno_OFF** | 18.39 / 28.274 | 14.06 / 28.131 | 10.70 / 28.146 | 8.90 / 28.068 | 7.47 / 27.693 |

(SSIM/LPIPSは `bilbao_ablation_raw_metrics.json` に全点収録。transmission_MB =
total_size_MB − anchor推定MB + G-PCC実測MB、rome/garden/legoと同一の換算規則)

ON自体のPSNR範囲は27.70〜28.29dBで、他の実験（rome: 25.8〜26.9dB）より全体に高め。
全OFF設定が同様の範囲に収まっており、外れ値は無い。

## 2. BD-Rate / BD-PSNR（ON を anchor として）

| config (OFFにした要素) | BD-Rate vs ON | BD-PSNR vs ON | PSNR重なり幅(BD-Rate) | PSNR重なり幅(BD-PSNR) |
|---|---|---|---|---|
| levelgate_OFF | **+21.95%** | **−0.144 dB** | 0.504 dB | 0.542 dB |
| causal_knn_OFF | **+16.80%** | **−0.103 dB** | 0.580 dB | 0.930 dB |
| context_OFF（causal_knn + anchor_cond_norm 同時OFF） | **+6.72%** | **−0.084 dB** | 0.593 dB | 0.616 dB |
| anchor_cond_norm_OFF | **+2.54%** | **−0.017 dB** | 0.499 dB | 0.891 dB |
| reno_OFF（G-PCC） | **−0.50%** | **+0.009 dB** | 0.577 dB | 0.882 dB |

BD-Rate正値 = そのコンポーネントを外すと同一PSNRでビット数が増える（＝コンポーネントが効いている）。
BD-PSNRは同じ方向性を別の軸で見たもので、負値 = 同一ビットレートでPSNRが下がる（＝コンポーネントが
効いている）。両指標は一貫した序列を示している：
**levelgate_OFF (+22.0% / −0.14dB) > causal_knn_OFF (+16.8% / −0.10dB) >
context_OFF (+6.7% / −0.08dB) > anchor_cond_norm_OFF (+2.5% / −0.02dB)**。

**reno_OFF（G-PCCへのフォールバック）だけが唯一ON側より僅かに"良い"方向**
（BD-Rate −0.50%、BD-PSNR +0.009dB）。ただしこの差はPSNR重なり幅内でもごく小さく、
事実上「RENOの有無はbilbaoのレート・歪み性能にほぼ影響しない」と読むのが妥当
（rome実験ではRENOを含むアブレーションは実施されておらず、今回のbilbaoが初めての
RENO単体OFFの定量評価）。

計算に使ったスクリプト: `paper/scripts/gather_ablation_bilbao.py`
（`paper/scripts/gather_ablation_extra_metrics.py` と同一の `pareto`/`strict`/`bd_rate`
関数, PCHIP補間・log-rate対PSNRのtrapezoid積分を流用。BD-PSNRは今回新規に追加した
`bd_psnr()` 関数で、rate対数軸上でPSNRをPCHIP補間し重なり区間で平均差分を取る）。
結果は `bilbao_ablation_raw_metrics.json` / `bilbao_bd_rate_vs_ON.json` に保存。
確認用プロット: `fig_ablation_bilbao.png`（`paper/figures/` や `.tex` には一切触れていない）。

### romeとの比較

| config | rome BD-Rate | bilbao BD-Rate |
|---|---|---|
| levelgate_OFF | +46.10% | +21.95% |
| causal_knn_OFF | +4.34% | +16.80% |
| context_OFF | +13.09% | +6.72% |
| anchor_cond_norm_OFF | +8.60% | +2.54% |
| reno_OFF | （未実施） | −0.50% |

levelgate_OFFはrome・bilbao双方で最大の寄与を示すが、寄与の絶対的な大きさは
bilbaoの方がromeの半分程度(+22.0% vs +46.1%)。一方 **causal_knn_OFFはromeでは
最小の寄与(+4.34%)だったのに対し、bilbaoでは2番目に大きい寄与(+16.80%)** となっており、
順序が入れ替わっている。context_OFFとanchor_cond_norm_OFFはどちらのシーンでも
中間〜小さい寄与で、大小関係はrome・bilbaoで一致（context_OFF > anchor_cond_norm_OFF）。
シーンによってどのコンポーネントが支配的かが変わる可能性があり、1シーンのみの
結果を汎化しない方がよい。

## 3. 学習時間（成功した最終試行の分数、NaN再試行回数は別記）

| config | λ=0.001 | λ=0.002 | λ=0.003 | λ=0.004 | λ=0.005 | 平均 | NaN総再試行回数 |
|---|---|---|---|---|---|---|---|
| ON | 172.2分 | 165.1分 | 159.8分(1) | 155.9分 | 149.0分 | 160.4分 | 1 |
| levelgate_OFF | 176.5分(1) | 170.0分 | 164.1分 | 157.2分 | 151.8分 | 163.9分 | 1 |
| causal_knn_OFF | 78.0分(2) | 78.9分(2,計3試行) | 76.3分(3,計4試行) | 79.2分(1) | 75.3分(3,計4試行) | 77.5分 | 11 |
| anchor_cond_norm_OFF | 170.2分 | 163.2分 | 155.8分(1) | 153.1分 | 149.8分(1) | 158.4分 | 2 |
| reno_OFF | 169.2分 | 164.4分 | 159.7分 | 154.2分(4,計5試行) | 148.0分※ | 159.1分 | 4 |
| context_OFF | 78.1分 | 77.4分 | 76.3分 | 75.7分 | 75.2分 | 76.5分 | 0 |

※reno_OFF λ=0.005は学習完了後の別処理でクラッシュ、evalのみ手動再実行（§4.1参照）。

causal_knn_OFFとcontext_OFF（causal_knnを含む）はcausal_knnを切ることで学習時間が
半分以下（~77-79分 vs ~149-177分）になる傾向はromeと同一。level_gate・anchor_cond_norm・
reno_OFFのOFF/ONは学習時間にほぼ影響しない。一方、**causal_knn_OFFはbilbaoでは
NaN再試行が最も多く発生したコンポーネント**（計11回、5λ中4λで複数回リトライ）で、
romeでの傾向（causal_knn_OFF全λで4+2+1+2=9回）と同程度に不安定。

## 4. 失敗・リトライの記録（透明性のため全件記載）

### 4.1 非NaNクラッシュからの手動復旧: reno_OFF λ=0.005
学習・ビットストリーム生成（`point_cloud/iteration_30000/`, `bitstreams/xyz_gpcc.npz`,
"Estimated sizes in MB"ログ行まで）は正常に完了していたが、`train.py`内の学習後の
診断処理`render_sets()`（`torch.cuda.synchronize()`呼び出し直後）で
`torch.AcceleratorError: CUDA error: an illegal memory access was encountered`が
発生しプロセスがクラッシュ（rc=1、NaN bailout非該当のため自動リトライされず）。
学習成果物が完全に残っていることを確認した上で、`eval_quant_variant.py`のみを
`run_ablation_bilbao_2026-12.py`の`eval_cmd_noacn_int8()`から正確なコマンドを
再構成して手動再実行し、再学習なしで復旧（PSNR=27.693、他の近傍λの値と整合性を
確認済み）。学習時間148.0分は元の（クラッシュした）試行のログから取得、評価のみ
別途再実行した旨を`timing_gpu1.jsonl`に注記。

### 4.2 NaN bailoutによる複数回リトライのサーガ（いずれも最終的に成功）
- **reno_OFF λ=0.004**: attempt1〜4で連続NaN（iter 16200/59.5分, 10800/16.5分,
  11800/24.5分, 14400/45.5分）、attempt5で成功（154.2分）。**全5試行の合計所要時間
  約300.2分**（最長のサーガ）。
- **causal_knn_OFF λ=0.003**: attempt1〜3で連続NaN（iter 11100/14.8分, 11000/14.3分,
  13600/23.0分）、attempt4で成功（76.3分）。合計約128.4分。
- **causal_knn_OFF λ=0.005**: attempt1〜3で連続NaN（iter 11400/16.0分, 12000/17.8分,
  11100/15.0分）、attempt4で成功（75.3分）。合計約124.1分。
- **causal_knn_OFF λ=0.002**: attempt1〜2でNaN（iter 11900/17.3分, 19600/42.8分）、
  attempt3で成功（78.9分）。合計約139.0分。
- 上記のほか、通常のバックグラウンド発生率の範囲内（1〜2回で解決）のNaNリトライが
  ON λ=0.003（1回）、levelgate_OFF λ=0.001（1回）、anchor_cond_norm_OFF λ=0.003・
  λ=0.005（各1回）、causal_knn_OFF λ=0.001（2回）、causal_knn_OFF λ=0.004（1回）で
  発生、いずれも特記すべきサーガとしては扱っていない。
- **context_OFF**: 5点すべて**NaNリトライ皆無**（causal_knnを切っているため学習が
  最も安定している可能性。romeでも同様の傾向が確認されている）。

### 4.3 「NaNにはならないが有限の巨大値に跳ねる」自己回復パターン
監視中、複数ジョブのtraining.logで loss が正常値(~0.03-0.05)と有限だが巨大な値
（最大で約1.5×10^10）の間を往復し、bailoutが発動する前に自己回復して完走する
パターンを繰り返し観測（例: `context_OFF` λ=0.002でiter~21300にLoss=14609947878が
記録された直後、次のティックでLoss=0.028に回復）。この現象はNaN bailoutの対象外
（文字列'nan'ではなく有限値のため）であり、rome実験でも同様のパターンが報告されて
おり、現状は静観以外の対処をしていない。

## 5. まとめ
- 全コンポーネントのBD-Rateが正の値（RENO単体を除く）であり、「コンポーネントは
  効いている」という認識はbilbaoでもおおむね妥当。
- 寄与度の大小関係: **levelgate_OFF(+22.0%) > causal_knn_OFF(+16.8%) >
  context_OFF(+6.7%) > anchor_cond_norm_OFF(+2.5%) > reno_OFF(−0.5%、ほぼ無影響)**。
  BD-PSNRも同一の序列（−0.144, −0.103, −0.084, −0.017, +0.009 dB）で裏付けられている。
- romeと比較すると、levelgate_OFFは双方で最大の寄与だが、**causal_knn_OFFの寄与の
  順位がromeでは最小(4位)だったのに対しbilbaoでは2位**に上昇している。シーン依存性が
  あることを示しており、1シーンだけでコンポーネントの重要度を一般化しない方がよい。
- reno_OFF（RENOを使わずG-PCCにフォールバック）はbilbaoではレート・歪み性能への
  影響がほぼゼロ（BD-Rate −0.5%、PSNR重なり幅0.58〜0.88dB内で測定誤差の範囲）。
  RENOの効果はシーンや設定に強く依存する可能性があり、romeではこの設定自体が
  未実施だったため、bilbaoが初めての定量的な評価となる。
- causal_knn_OFFとcontext_OFFは学習時間を半分以下に短縮する一方、causal_knn_OFFは
  本実験中最もNaNリトライが頻発したコンポーネントだった（計11回）。
- 全5インシデント（非NaNクラッシュ1件＋NaN複数回サーガ4件）はいずれも最終的に
  解決済みで、30ジョブ全ての`quant_eval_int8_noacn.json`が揃っている。データの
  欠損・未解決の問題は無い。
