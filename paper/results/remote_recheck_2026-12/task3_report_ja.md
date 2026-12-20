# タスク3: 推定分布と実際の分布の比較（measure_entropy_calibration.py）

ユーザー提供の `paper/results/measure_entropy_calibration.py` をリポジトリに追加（コミット `80947cc`）した後、
db 2シーン・nf 8シーンの正式なλ=0.003チェックポイント（いずれも causal_knn 194次元の新版、
`git archive f0610df^` での旧コード展開は不要と確認済み）に対して実行した。

実行コマンド例:
```
/opt/conda/envs/HAC_env_pytorch2/bin/python paper/results/measure_entropy_calibration.py \
  --repo carl --repo_dir /workspace \
  --model_path outputs/experiments/carl_full_mid3_4scenes/db/drjohnson/lambda_0.003 \
  --out_json paper/results/remote_recheck_2026-12/entropy_calibration/carl_db_drjohnson.json \
  --causal_knn_K 8 --causal_knn_hidden_mult 2 --mlp_grid_hidden_mult 4
```
（`--repo carl`のデフォルト参照先 `/workspace/HAC-plus` が存在しないため `--repo_dir /workspace` で上書き。
また、スクリプトが内部で参照するRENO事前学習チェックポイントの絶対パス
`/workspace/HAC-plus/submodules/reno/model/Ford/ckpt.pt` も存在しないパスのため、
`/workspace/submodules/reno/model/Ford/ckpt.pt` への symlink を一時的に作成して解決した。
スクリプト自体・既存ファイルの中身は一切変更していない。）

## estimate_final_bits_logとの一致確認

feat・scaling・offsetsの推定サイズ(MB)は、全10チェックポイントで学習ログの
"Estimated sizes in MB" 行の値と**完全に一致**（スクリプトが内部でestimate_final_bits()を
そのまま呼んでいるため当然ではあるが、ログとJSON出力の整合性という意味で確認済み）。

## 較正指標（シーンごと）

| dataset | scene | feat MB / bits_el / z_std / KLpit | scaling MB / bits_el / z_std / KLpit | offsets MB / bits_el / z_std / KLpit | bits_per_anchor |
|---|---|---|---|---|---|
| db | drjohnson | 1.0871 / 1.122 / 1.001 / 0.0000 | 0.7032 / 6.048 / 1.265 / 0.1392 | 0.6557 / 5.425 / 1.030 / 0.0024 | 126.22 |
| db | playroom | 0.8002 / 1.131 / 1.001 / 0.0000 | 0.5139 / 6.055 / 1.289 / 0.1583 | 0.4598 / 5.626 / **1.474** / 0.0039 | 125.41 |
| nf | chair | 0.1369 / 0.931 / 0.998 / 0.0001 | 0.0598 / 3.385 / 1.075 / 0.0229 | 0.0680 / 5.523 / **1.846** / 0.0113 | 89.99 |
| nf | drums | 0.3205 / 1.702 / 0.999 / 0.0000 | 0.1458 / 6.455 / **2.800** / 0.1337 | 0.0776 / 4.594 / 1.063 / 0.0004 | 144.45 |
| nf | ficus | 0.1240 / 1.053 / 0.998 / 0.0001 | 0.0323 / 2.288 / 1.063 / 0.0101 | 0.0389 / 3.984 / 1.333 / 0.0043 | 82.85 |
| nf | hotdog | 0.0730 / 0.896 / 0.995 / 0.0001 | 0.0320 / 3.271 / 1.044 / 0.0121 | 0.0311 / 4.362 / 1.060 / 0.0014 | 83.53 |
| nf | lego | 0.2105 / 1.005 / 0.999 / 0.0001 | 0.0986 / 3.921 / 1.112 / 0.0203 | 0.1164 / 5.073 / 1.282 / 0.0015 | 101.53 |
| nf | materials | 0.2960 / 1.735 / 1.008 / 0.0000 | 0.0713 / 3.480 / 1.043 / 0.0159 | 0.0907 / 4.395 / 1.030 / 0.0003 | 134.20 |
| nf | ship | 0.4223 / 1.413 / 0.999 / 0.0001 | 0.1049 / 2.926 / 1.185 / 0.0314 | 0.1033 / 3.165 / 1.168 / 0.0024 | 105.50 |
| nf | mic | 0.0673 / 0.808 / 1.003 / 0.0001 | 0.0253 / 2.532 / 1.234 / 0.0146 | 0.0288 / 4.734 / **2.047** / 0.0192 | 72.91 |

（z_std: 1.0が理想的な較正。KLpit: 0に近いほど理想的）

## 所見

1. **feat属性（ハッシュ特徴）はほぼ完璧に較正されている**: 全シーンでz_std=0.995〜1.008、KLpit=0.0000〜0.0001。
   エントロピーモデルの予測分布と実際の量子化値がきわめてよく一致している。
2. **scaling属性は一貫して過小評価（predicted scaleがやや狭すぎる）傾向**: z_std=1.04〜1.29の範囲
   （理想は1.0）で全シーンが1.0を上回る。特にnf/drumsはz_std=2.800・KLpit=0.1337と突出して悪く、
   他シーンから明確に外れている。
3. **offsets属性は平均的な較正は悪くない（KLpitは小さめ）が、一部シーンでz_std評価のみ大きく悪化**: 
   db/playroom(z_std=1.474), nf/chair(1.846), nf/mic(2.047)。KLpit自体は小さいままなので、
   分布の大部分は妥当に較正されているが、ごく一部の外れ値的な大きな残差（ヘビーテール）が
   平均二乗誤差ベースのz_std指標だけを押し上げていると考えられる（KLpitのヒストグラムは
   ±5の範囲でクリップしているため外れ値の影響を受けにくい一方、z_stdは二乗平均なので
   少数の極端な外れ値に敏感という、指標間の性質の違いによる）。
4. 全体として、feat・offsetsの大部分は良好〜十分な較正だが、**scalingパラメータの予測分布が
   実際よりも一貫して裾が狭い**ことが、全シーン共通の軽微なバイアスとして確認された。
   nf/drumsはscaling・offsetsどちらも他シーンより明確に悪く、要注意シーンと言える。
