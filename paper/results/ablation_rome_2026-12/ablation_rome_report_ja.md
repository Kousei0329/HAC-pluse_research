# rome コンポーネント・アブレーション 結果レポート

対象シーン: BungeeNeRF/rome。4つのOFF設定（`context_OFF`, `causal_knn_OFF`,
`levelgate_OFF`, `anchor_cond_norm_OFF`）× λ∈{0.001, 0.002, 0.003, 0.004, 0.005} の
計20ジョブ（ON 5点は依頼2の `carl_retrain_bungee_mip360_2026-12` を再利用）。
全20ジョブ、`quant_eval_int8_noacn.json`（int8量子化・anchor_cond_norm sizeを含めない計測）
が揃った時点のデータ。

## 1. シーンごとの指標（rome, int8, anchor_cond_norm size除外）

| config | λ=0.001 | λ=0.002 | λ=0.003 | λ=0.004 | λ=0.005 |
|---|---|---|---|---|---|
| **ON** size(MB)/PSNR | 18.95 / 26.861 | 14.12 / 26.784 | 11.21 / 26.402 | 9.38 / 26.176 | 7.71 / 25.824 |
| **context_OFF** | 20.14 / 26.897 | 14.27 / 26.501 | 11.15 / 26.390 | 9.39 / 26.092 | 7.86 / 25.823 |
| **causal_knn_OFF** | 19.70 / 26.802 | 14.75 / 26.715 | 11.05 / 26.356 | 9.11 / 26.129 | 8.14 / 25.947 |
| **levelgate_OFF** | 18.77 / 26.584 | 13.92 / 26.222 | 11.55 / 25.861 | 9.27 / 25.826 | 8.36 / 25.657 |
| **anchor_cond_norm_OFF** | 19.15 / 26.853 | 14.03 / 26.634 | 11.34 / 26.337 | 9.45 / 26.128 | 8.81 / 25.916 |

(SSIM/LPIPSは `rome_ablation_raw_metrics.json` に全点収録)

## 2. BD-Rate（ON を anchor として、公式スクリプトの pareto/strict/PCHIP ロジックを再利用）

| config (OFFにした要素) | BD-Rate vs ON | PSNR重なり幅 |
|---|---|---|
| context_OFF（context系2つ同時OFF） | **+13.09%** | 1.037 dB |
| causal_knn_OFF | **+4.34%** | 0.855 dB |
| levelgate_OFF | **+46.10%** | 0.760 dB |
| anchor_cond_norm_OFF | **+8.60%** | 0.936 dB |

正値 = そのコンポーネントを外すと同一PSNRでビット数が増える（＝コンポーネントが効いている）。
**level_gate が突出して最も寄与が大きい**（+46.1%）。次いでcontext系（+13.09%、2要素同時OFF）、
anchor_cond_norm（+8.60%）、causal_knn（+4.34%、単体では最も寄与が小さい）。
context_OFFはcausal_knnとanchor_cond_normの両方を切っているにもかかわらず、
anchor_cond_norm_OFF単体(+8.60%)とさほど変わらない上振れ幅であり、非加算的・重複的な
寄与がある可能性を示唆する（以前の暫定値から大きくは変わらない傾向）。

計算に使ったスクリプト: `paper/results/ablation_rome_2026-12/rome_ablation_raw_metrics.json` から
`paper/results/compute_bd_rate_carlgs_vs_all.py` と同一の `pareto`/`strict`/`bd_rate`
関数（PCHIP補間、log-size対PSNRのtrapezoid積分）を適用。結果は
`paper/results/ablation_rome_2026-12/bd_rate_vs_ON.json` に保存。

### RDカーブでの目視確認（levelgate_OFFの+46.1%は補間のアーティファクトではない）
`rome_ablation_rd.png` を参照。levelgate_OFF（赤）だけが他4本から明確に下・右に
シフトしており、5点すべてで一貫して劣化している（補間区間の端で起きる見かけ上の
効果ではない）。特にλ=0.003が顕著: ON=11.21MB/26.40dB に対し
levelgate_OFF=11.55MB/25.86dB で、**同じλなのにサイズが大きくPSNRも0.54dB低い**
（両軸で劣化）。PSNR重なり幅が他（0.86〜1.04dB）より狭い0.76dBなのも、
levelgate_OFFのカーブ全体が下にシフトしていて最高到達PSNR（λ=0.001で26.58dB）が
ONの最低PSNR（λ=0.005で25.82dB）にようやく届く程度しかないことをそのまま
反映しているだけで、計算上のクセではない。

## 3. 学習時間

| config | λ=0.001 | λ=0.002 | λ=0.003 | λ=0.004 | λ=0.005 |
|---|---|---|---|---|---|
| ON | 187.5分 | 182.5分 | 174.9分 | 170.2分 | 165.2分 |
| context_OFF | 80.8分 | 80.7分 | 79.0分 | 79.5分 | 79.2分 |
| causal_knn_OFF | 85.2分 | 84.0分 | 83.1分 | 82.5分 | 82.0分 |
| levelgate_OFF | 183.0分(attempt4成功) | 177.5分(attempt1成功、単独再実行) | 170.1分(attempt2成功) | 167.6分 | 161.1分(attempt2成功) |
| anchor_cond_norm_OFF | 185.4分 | 179.3分 | 173.9分 | 168.8分 | 165.3分 |

causal_knn_OFFとcontext_OFF（causal_knnを含む）は causal_knn を切ることで学習時間が
約半分（~80分 vs ~170〜190分）になる。level_gateとanchor_cond_normのOFF/ONは
学習時間にほぼ影響しない。

## 4. 失敗・リトライの記録（透明性のため全件記載）

### 4.1 NaN bailout による自動リトライ（`nan_retries_gpu{0,1}.jsonl`）
- **ON** λ=0.005: バグ修正前のbailoutロジックで持続的NaNを手動検知・対応（既報）。
- **levelgate_OFF** λ=0.003: attempt1でNaN、attempt2で成功（170.1分）。
- **levelgate_OFF** λ=0.001: attempt1〜3で連続NaN（iter 11000/10500/11500）、
  attempt4で成功（183.0分）。
- **levelgate_OFF** λ=0.005: attempt1でNaN（iter 12000）、attempt2で成功（161.1分）。
- **causal_knn_OFF** 各λ: バグ修正前のbailoutロジックでの手動対応1件（既報）を除き、
  λ=0.001(4 attempts)、λ=0.005(2 attempts)、λ=0.002(1 attempt)、λ=0.004(2 attempts)
  でNaNリトライ発生、いずれも最終的に成功。
- **anchor_cond_norm_OFF** λ=0.003: attempt1でNaN、以降成功。
- **context_OFF**: 5点すべて**NaNリトライ皆無**（causal_knnを切っているため学習が
  最も安定している可能性）。

### 4.2 「NaNにはならないが有限の巨大値に跳ねる」自己回復パターン
anchor_cond_norm_OFFの5点中4点（λ=0.003のattempt2, λ=0.005, λ=0.002, λ=0.004）で、
lossが正常値(~0.03-0.05)と有限だが巨大な値（最大で約1.5×10^10）の間を往復し、
bailoutが発動する前に自己回復して完走するパターンを観測（`grep -c nan` で0件確認済み）。
levelgate_OFF λ=0.002（後述の最終再実行時）にも一時的に同様のスパイク
（Loss=8337086459...）が観測されたが、これも自己回復し正常完了した。
この現象はNaN bailoutの対象外であり、現状は静観以外の対処をしていない。

### 4.3 GPU並列運用（ユーザー指示による）
GPU1が先に割当分を完了したタイミングで、ユーザーの指示
「GPUを空きなく並列に使って実験をしていってね」に基づき、GPU0が未着手だった
`levelgate_OFF` λ∈{0.002, 0.004} をGPU1で並列に先行実行する運用に切り替えた
（`LAMBDAS`環境変数をrun_ablation_rome.pyに追加、出力先パスがlambda単位で
独立しているため、`quant_eval_int8_noacn.json`の存在チェックによる安全なskipが機能する設計）。

### 4.4 levelgate_OFF λ=0.002 の経緯（最も特筆すべき失敗系列）
1. **1回目の失敗**: GPU1での並列実行中、iter ~5000付近（持続的な非有限勾配の警告が
   多発していた最中）に`torch.AcceleratorError: CUDA error: an illegal memory access
   was encountered`（SSIM計算の`.cuda()`呼び出し内）でプロセスがクラッシュ（rc=1）。
   これはNaN bailoutが検知する「persistent NaN loss」パターンではなく、
   **ハードクラッシュ（非ゼロrc、bailout未発動）のため、現状のリトライロジック
   （`if killed_for_nan or (rc==0 and training_log_ended_in_nan)`）では
   一切リトライされず、attempt1のまま即FAILED**となった。
2. ユーザーに報告の上「再実行して」と明示的な指示を受け、GPU1単独で再実行。
3. **2回目の失敗**: このGPU1再実行も起動から7.1分でrc=1により独自に失敗
   （クラッシュの詳細ログは、後述の監視ミスにより上書きされ**消失**）。
4. **監視ミス**: 再実行から約12分後の定期チェックで、training.logのスナップショット
   （iter 5200、正常なloss値）を見て「順調に進行中」と誤判断。実際にはこの時点で
   既にプロセスは死んでいた（training.logはクラッシュ直前の最後の内容のまま
   更新が止まっていたが、それを見抜けなかった）。
5. この誤判断の結果、GPU0が自分の順番で`levelgate_OFF` λ=0.002に到達した際、
   「GPU1がまだ使用中なので衝突を避けるためGPU0を止める」という**不要な判断**で
   GPU0のタスクを停止してしまった（実際にはGPU1は既に死んでいたため衝突は
   発生していなかった）。
6. 以降、driver logとプロセスの生存確認（`ps`でPIDとCPU時間の増加を確認）を
   必須化する運用に修正。GPU0のみで同一ジョブを三度目に単独再実行し、
   iter 10500〜12000の既知の危険地帯も含め、最後まで異常なく完走
   （177.5分、rc=0、NaN出現ゼロ）。

**教訓として記録**: `run_ablation_rome.py`のリトライロジックは、persistent NaN loss
（bailoutによるkillまたはrc=0での末尾NaN）のみをリトライ対象としており、
本件のようなrc!=0のハードクラッシュ（illegal memory access等）は**一切リトライされず
即座にFAILEDになる**という既知のギャップがある。ユーザーの標準指示に従い、
このスクリプト自体は変更していない（手動での単独再実行のみで対応）。

## 5. まとめ
- 全コンポーネントがBD-Rateで正の値（外すとビット数増）であり、「コンポーネントは
  効いている」という認識は妥当。
- 寄与度の大小関係: **level_gate(+46.1%) ≫ context系(+13.1%, 2要素) >
  anchor_cond_norm(+8.6%) > causal_knn(+4.3%)**。
- causal_knnは計算コストの寄与が大きい（学習時間を倍以上に増やす）割に、
  BD-Rateへの寄与は4コンポーネント中最小。
- level_gateの単体寄与が際立って大きく、このコンポーネントがrome全体の
  レート最適化に最も重要な役割を果たしている。
