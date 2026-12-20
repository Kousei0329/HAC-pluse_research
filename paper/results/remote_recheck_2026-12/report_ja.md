# CARL-GS チェックポイント再調査レポート（2026-12-20）

学習のやり直し・`.tex`編集・既存ファイルの上書きはしていません。生成物はすべて
`paper/results/remote_recheck_2026-12/` 配下（本ファイル、`recheck_sizes_versions.py`、
`task1_sizes.{json,csv}`、`task2_versions.{json,csv}`、`unresolved.json`）です。

全76チェックポイント（db 2シーン×5λ、nf 8シーン×5λ、bungeenerf 6シーン×2λ、
mipnerf360 7シーン×2λ）について、正式JSON（`paper/results/carl_on_partb_db_nf_full5pt.json`
/ `paper/results/bungeenerf_mip360_quant_eval.json`）のpsnrと、ディスク上の
`quant_eval_int8*.json`のpsnrを突き合わせて一致確認済み（`unresolved.json`は空）。

## タスク1: 伝送サイズの測り直し

### データセット平均（旧=ACN除外後の推定サイズ、新=xyz_gpcc.npz実測に置換）

| dataset | λ | n | 旧平均(MB) | 新平均(MB) | 差分 | psnr平均 |
|---|---|---|---|---|---|---|
| db | 0.001 | 2 | 5.1345 | 5.0936 | -0.0409 | 30.4036 |
| db | 0.002 | 2 | 3.7455 | 3.7060 | -0.0396 | 30.3426 |
| db | 0.003 | 2 | 2.9430 | 2.9107 | -0.0323 | 30.1968 |
| db | 0.004 | 2 | 2.5369 | 2.5053 | -0.0316 | 30.1303 |
| db | 0.005 | 2 | 2.1692 | 2.1420 | -0.0272 | 29.8963 |
| nf | 0.001 | 8 | 1.2078 | 1.1880 | -0.0198 | 33.6307 |
| nf | 0.002 | 8 | 0.8212 | 0.8033 | -0.0179 | 32.9816 |
| nf | 0.003 | 8 | 0.6949 | 0.6788 | -0.0161 | 32.5883 |
| nf | 0.004 | 8 | 0.5636 | 0.5487 | -0.0149 | 32.0219 |
| nf | 0.005 | 8 | 0.5164 | 0.5039 | -0.0125 | 31.6675 |
| bungeenerf | 0.001 | 6 | 18.6470 | 19.5965 | **+0.9495** | 27.3507 |
| bungeenerf | 0.005 | 6 | 7.4767 | 8.1805 | **+0.7038** | 26.4617 |
| mipnerf360 | 0.001 | 7 | 12.6176 | 12.4366 | -0.1810 | 29.5369 |
| mipnerf360 | 0.005 | 7 | 5.4498 | 5.3267 | -0.1231 | 28.9771 |

db/nfの「旧平均」は、quant_eval_int8.json（AnchorCondNorm込み）からACNの実int8オーバーヘッド
**1.4026MB**（`db/drjohnson/lambda_0.003`で実測・検証済み：int8=4.7319MB, int8_noacn=3.3293MB,
差=1.4026MB）を引いた後の値。これは正式JSON（int8_noacn）の値と一致する。

**重要な発見（bungeenerfのみサイズが増える）**: bungeenerfはvoxel_size=0で学習されており、
`estimate_final_bits_log`内の推定位置情報サイズが全シーン・全λで**一律0.0001MB**という
明らかな過小評価になっていた。実際に`bitstreams/xyz_gpcc.npz`（微調整後のRENOで実際に
符号化したファイル）を見ると、位置情報は0.56〜1.11MBあり、総サイズに対して約+3.8%
（λ=0.001平均）〜+9.4%（λ=0.005平均）の上方修正が必要。`xyz_gpcc.npz`内のvoxel_size値は
3.5e-5〜8.0e-5と、学習時指定の0ではなく自動決定された極小値が使われていた。
一方、db/nf/mipnerf360は推定と実測の差が小さく、むしろ実測の方がわずかに小さい
（新サイズが旧サイズより0.01〜0.18MB程度小さくなる）方向で、サイズが縮む側の補正だった。
mipnerf360のvoxel_sizeは全シーンで明示的な0.001（学習時指定どおり）。

シーン別の全テーブルは `task1_sizes.csv` / `task1_sizes.json` を参照（旧サイズ、ACN込み
total_size_MB、ACN除外後サイズ、推定anchor、実測anchor、reno_adapted.ptサイズ、新サイズ、
psnrをすべて記録）。

### bungeenerf・ACN込み/除外の扱いについて（想定と異なっていた点）

bungeenerf/mipnerf360には `quant_eval_int8_noacn.json` が存在しない（ACN除外オプションを
使わずに評価されている）。しかし実際のmlp_size_MBは全シーン・全λで一律0.4471MBと、
db/nfの「ACN除外後」の値（0.4475MB前後）とほぼ同じだった。チェックポイント内の
`anchor_cond_norm`パラメータ数（367,680個）をint8換算すると約0.368MBになるはずだが、
0.4471MBにはその分が含まれていない。つまり **bungeenerf/mipnerf360を評価した当時の
コードには、そもそもACNサイズをmlp_size_MBに加算する処理自体が存在しなかった**
（db/nf評価時の新しいコードで初めて追加された機能）。したがってbungeenerf/mipnerf360の
「旧サイズ」はタスク2で判明した版の違いにより、**最初からACN除外相当であり、1.4026MBを
引く補正は不要**と判断した（上の表の「旧平均」はこの判断を反映済み）。

## タスク2: コードの版の棚卸し

`checkpoint.pth`内`causal_knn.correction.0.weight`の入力次元と`gate.weight`の有無で、
きれいに2つの版に分かれていた（**同一データセット内での版の混在はなし**）。

| dataset | correction.0.weight 入力次元 | gate.weight | causal_knn_K | causal_knn_hidden_mult | mlp_grid_hidden_mult | anchor_rate_weight | seed |
|---|---|---|---|---|---|---|---|
| db | 194（新版） | あり | 8 | 2 | 4 | 1.0 | 42（λ0.001-0.004）/ 45（λ0.005） |
| nf | 194（新版） | あり | 8 | 2 | 4 | 1.0 | 42 |
| bungeenerf | 192（旧版） | なし | 8 | 2 | 4 | **未指定（学習スクリプトに該当引数なし）** | 42 |
| mipnerf360 | 192（旧版） | なし | 8 | 2 | 4 | **未指定（学習スクリプトに該当引数なし）** | 42 |

`causal_knn_K`・`causal_knn_hidden_mult`・`mlp_grid_hidden_mult`は全データセットで一致（8/2/4）。
一方`anchor_rate_weight`はbungeenerf/mipnerf360の学習ログのNamespaceに引数自体が存在せず
（当時の学習スクリプトにこのオプションが無かった）、db/nfだけ`anchor_rate_weight=1.0`が
明示的に指定されている。

`git log`で確認したところ、コミット`f0610df`（"Add causal_knn distance-aware gate,
anchor_rate_weight decoupling, and update HAC++/CARL-GS NeRF-Synthetic low-rate numbers..."）
がまさにこの変更点（gate追加・194次元化・anchor_rate_weight分離）を導入したコミットで、
bungeenerf/mipnerf360（2026-10-15実行）はこのコミットより前のコード、db/nf
（2026-12実行）はこのコミット以降のコードで学習・評価されたことと整合する。
**つまり、論文のTanks and Temples以外の4データセットのうち、bungeenerf/mipnerf360だけが
causal_knnの旧版（gateなし・192次元）で、db/nf/（恐らくT&Tも）は新版という、版の混在が
確認された。**

全チェックポイントの詳細は `task2_versions.csv` / `task2_versions.json` を参照。

## タスク3: 推定分布と実際の分布の比較 — 実行不可

依頼にあった `paper/results/measure_entropy_calibration.py` を `/workspace`・
`/root/HAC-pluse_research` の両リポジトリで探したが、現在のファイルシステム上にも、
両リポジトリの全コミット履歴（`git log --all`）上にも**一度も存在しなかった**
（`entropy_calibration`・`measure_entropy`で検索してヒットなし。似た名前の
`utils/entropy_models.py`はあるが、別物でCLIスクリプトではない）。
このスクリプト自体が見つからない／そもそも存在しないため、タスク3は実行できなかった。
新規にこの規模の計測スクリプトを一から書き起こすことは依頼の範囲（既存ツールでの再計測）
を超えると判断し、行っていない。`measure_entropy_calibration.py`に心当たりがあれば
教えてもらえれば、それを使って改めて実行する。

このため `entropy_calibration/` ディレクトリのみ作成し、中身は空。

## 4. 実行できなかったもの・見つからなかったもの

- タスク3（エントロピー較正の測定）: `measure_entropy_calibration.py` が存在しないため全面的に実行不可。
- `f0610df^`の旧コード展開（タスク3の前提作業）も、タスク3自体が実行不可のため未実施。
- 上記以外（タスク1・タスク2）は全76チェックポイントで完全に実行・照合できた（`unresolved.json`は空）。

## 5. 作成したファイル一覧

すべて `paper/results/remote_recheck_2026-12/` 配下。

- `recheck_sizes_versions.py` — タスク1・2を自動化した読み取り専用スクリプト（再実行可能）
- `task1_sizes.json` / `task1_sizes.csv` — 全76チェックポイントの旧/新サイズ・psnr等
- `task2_versions.json` / `task2_versions.csv` — 全76チェックポイントのcausal_knn版・学習ハイパラ
- `unresolved.json` — 突き合わせに失敗したエントリの記録（今回は空）
- `report_ja.md` — 本レポート
- `entropy_calibration/` — タスク3用に作成したが空のディレクトリ（スクリプト不在のため）
