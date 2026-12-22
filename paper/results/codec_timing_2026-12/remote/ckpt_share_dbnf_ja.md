# DB/NF CARL-GSチェックポイント配布レポート（2026-12-22）

依頼：Table 7のHAC++・参考手法の再計測用に、DB/NF（計20チェックポイント、λ=0.001/0.005）のCARL-GSチェックポイントを依頼者PC（RTX 4070 Ti SUPER）に渡せる形でまとめる。学習・評価は行っていない。

## 1. 学習に使ったコードのコミットハッシュ

各チェックポイントの`outputs.log`にはコミットハッシュ自体は記録されていないため、各チェックポイントの学習開始時刻（`outputs.log`先頭行のタイムスタンプ）の直前のコミットを推定値として示す。

| 学習開始時刻の範囲 | 直前のコミット |
|---|---|
| 2026-12-14 04:01 〜 2026-12-14 18:11（18チェックポイント：db/drjohnson, db/playroom, nf/chair, nf/drums, nf/ficus, nf/hotdog, nf/lego, nf/materials, nf/ship の全λ） | `48cb2569c7e04e5ebab46ab53930c5ad703df815`（"Add CARL-ON Part B mid-lambda results for db/nerf_synthetic"） |
| 2026-12-15 03:32 〜 2026-12-15 05:55（2チェックポイント：nf/mic の λ=0.001, 0.005） | `24ff7e087fa79f8a49f0d47b608cc45e43f341ab`（"Add full 5-point RD sweep for db/nerf_synthetic (7 scenes, excl. mic)"） |

`git diff --stat 48cb2569..24ff7e08 -- train.py eval_quant_variant.py scene/ arguments/ utils/ gaussian_renderer/ submodules/reno/` は**差分なし**であることを確認した。すなわち上記2つのコミットの間で学習・評価に関わるコードは一切変更されておらず、**20チェックポイントすべてが実質的に同一の学習・評価コードで訓練されている**（ハッシュが2通りに分かれるのは学習開始タイミングの違いによるものであり、コードの違いではない）。

## 2. 各チェックポイントの最後のiteration・含めたファイル・無かったファイル

全20チェックポイントとも、最後（かつ唯一）のiterationは `iteration_30000`。含めたファイル一式（`cfg_args`、`outputs.log`、`cameras.json`、`reno_adapted.pt`、`bitstreams/`全体、`point_cloud/iteration_30000/`全体）はすべて存在し、**欠落ファイルは0件**だった。

| scene | λ | 最後のiteration | 欠落ファイル |
|---|---|---|---|
| db/drjohnson | 0.001 | iteration_30000 | なし |
| db/drjohnson | 0.005 | iteration_30000 | なし |
| db/playroom | 0.001 | iteration_30000 | なし |
| db/playroom | 0.005 | iteration_30000 | なし |
| nerf_synthetic/chair | 0.001 | iteration_30000 | なし |
| nerf_synthetic/chair | 0.005 | iteration_30000 | なし |
| nerf_synthetic/drums | 0.001 | iteration_30000 | なし |
| nerf_synthetic/drums | 0.005 | iteration_30000 | なし |
| nerf_synthetic/ficus | 0.001 | iteration_30000 | なし |
| nerf_synthetic/ficus | 0.005 | iteration_30000 | なし |
| nerf_synthetic/hotdog | 0.001 | iteration_30000 | なし |
| nerf_synthetic/hotdog | 0.005 | iteration_30000 | なし |
| nerf_synthetic/lego | 0.001 | iteration_30000 | なし |
| nerf_synthetic/lego | 0.005 | iteration_30000 | なし |
| nerf_synthetic/materials | 0.001 | iteration_30000 | なし |
| nerf_synthetic/materials | 0.005 | iteration_30000 | なし |
| nerf_synthetic/mic | 0.001 | iteration_30000 | なし |
| nerf_synthetic/mic | 0.005 | iteration_30000 | なし |
| nerf_synthetic/ship | 0.001 | iteration_30000 | なし |
| nerf_synthetic/ship | 0.005 | iteration_30000 | なし |

tarball内には、各チェックポイントごとに以下が含まれる（`test/`・`train/`・`input.ply`・他のiterationは含めていない。tarball内の`checkpoint.pth`数・`point_cloud.ply`数をカウントしてそれぞれ20件であることを確認済み、`test/`/`train/`/`input.ply`は0件であることも確認済み）：
- `cfg_args`
- `outputs.log`
- `cameras.json`
- `reno_adapted.pt`
- `bitstreams/`（`x_bound_min.pkl`, `x_bound_max.pkl`, `xyz_gpcc.npz`, `feat_*.b`, `offsets_*.b`, `scaling_*.b`, `hash.b`, `masks.b` 等）
- `point_cloud/iteration_30000/`（`point_cloud.ply`, `checkpoint.pth`）

## 3. causal_knn.correction.0.weightの入力次元・gate.weightの有無

`checkpoint.pth`は `{opacity_mlp, cov_mlp, color_mlp, encoding_xyz, grid_mlp, deform_mlp, causal_knn, anchor_cond_norm}` という8個のサブモジュールstate_dictを持つdict構造で、`causal_knn`サブdict内のキーは`correction.0.weight`（prefixなし）。

全20チェックポイントで **input_dim=194、gate.weightあり** を確認した（期待通り、距離ゲート入りの現行アーキテクチャ）。

| scene | λ | input_dim | has_gate |
|---|---|---|---|
| db/drjohnson | 0.001 / 0.005 | 194 / 194 | True / True |
| db/playroom | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/chair | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/drums | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/ficus | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/hotdog | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/lego | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/materials | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/mic | 0.001 / 0.005 | 194 / 194 | True / True |
| nerf_synthetic/ship | 0.001 / 0.005 | 194 / 194 | True / True |

## 4. 各チェックポイントのsource_path（cfg_args）

| scene | source_path |
|---|---|
| db/drjohnson | `/workspace/data/db/drjohnson` |
| db/playroom | `/workspace/data/db/playroom` |
| nerf_synthetic/chair | `/workspace/data/nerf_synthetic/chair` |
| nerf_synthetic/drums | `/workspace/data/nerf_synthetic/drums` |
| nerf_synthetic/ficus | `/workspace/data/nerf_synthetic/ficus` |
| nerf_synthetic/hotdog | `/workspace/data/nerf_synthetic/hotdog` |
| nerf_synthetic/lego | `/workspace/data/nerf_synthetic/lego` |
| nerf_synthetic/materials | `/workspace/data/nerf_synthetic/materials` |
| nerf_synthetic/mic | `/workspace/data/nerf_synthetic/mic` |
| nerf_synthetic/ship | `/workspace/data/nerf_synthetic/ship` |

（λ=0.001/0.005とも同一source_path。DB/NFは`cfg_args`のvoxel_sizeが明示的な非ゼロ値であり、BungeeNeRF/Mip-NeRF360のような`--voxel_size 0.0`センチネルは使われていないことを確認済み——DB/NFはvoxel_size=0.0由来のNaNバグの対象外。）

## 5. tar.gzのサイズ・sha256・渡した方法

- ファイル: `carl_dbnf_ckpt_2026-12.tar.gz`（圧縮前の元データ合計: 約0.672 GB、圧縮後: **214,252,566 bytes（約204.3 MiB）**）
- sha256: `36ea78a389f3435033fe679af9380c66952f99c01d9bfcc0f720eba704e885b9`
- 2 GiB未満のため分割は不要だった。

**渡した方法**: 依頼手順a（`gh release create`によるGitHubリリースへのアップロード）を試みたが、本PC環境には`gh` CLIが導入されておらず（`apt-get install gh`も対応パッケージが見つからず失敗）、`gh`を認証するためのGitHubトークンも利用できる状態になかったため、実行できなかった。

依頼手順bに従い、作成したファイルの場所と大きさを報告して一旦停止していたが、その後ユーザーから「重み共有のためにすべきことをして欲しい」との指示を受けたため、SendUserFileツール（ユーザー宛の添付ファイル送信、1ファイルあたり30MiB上限）で配布した：

- `tar.gz`本体（204.3 MiB）は30MiB上限を超えるため、`split -b 25M -d -a 2` で25MiBずつ9分割（`carl_dbnf_ckpt_2026-12.tar.gz.part00`〜`part08`）し、全9パートをユーザーに送信済み。
- 結合コマンド: `cat carl_dbnf_ckpt_2026-12.tar.gz.part* > carl_dbnf_ckpt_2026-12.tar.gz`
- 結合後のsha256は上記 `36ea78a389f3435033fe679af9380c66952f99c01d9bfcc0f720eba704e885b9` と一致するはずなので、依頼者PC側で結合後に必ず検証すること。
- 元ファイル・分割ファイルとも `/workspace/` 直下に残置（リポジトリには含めていない）。

GitHubリリースでの配布は未達のままだったが、ユーザーから「gitで共有できないか」との追加指示を受け、**git上の専用ブランチ経由での配布**に切り替えた：

- `gh` CLIの代わりに、既存の分割パート（`carl_dbnf_ckpt_2026-12.tar.gz.part00`〜`part08`、各25MiB以下）をそのまま通常のgitオブジェクトとしてコミット（GitHubの単一ファイル100MB上限を各パートとも下回るため、Git LFSなしで通常pushが可能）。
- mainブランチの履歴をバイナリで汚さないよう、専用ブランチ `ckpt/dbnf-2026-12` を作成し、`ckpt_share/carl_dbnf_ckpt_2026-12/` 以下に9パート＋`README.md`（結合コマンドとsha256を記載）を配置してコミット・push済み。
- 依頼者PC側での受け取り手順:
  ```
  git fetch origin ckpt/dbnf-2026-12
  git checkout ckpt/dbnf-2026-12 -- ckpt_share/carl_dbnf_ckpt_2026-12/
  cd ckpt_share/carl_dbnf_ckpt_2026-12
  cat carl_dbnf_ckpt_2026-12.tar.gz.part* > carl_dbnf_ckpt_2026-12.tar.gz
  sha256sum carl_dbnf_ckpt_2026-12.tar.gz   # 36ea78a389f3435033fe679af9380c66952f99c01d9bfcc0f720eba704e885b9 と一致確認
  tar -xzf carl_dbnf_ckpt_2026-12.tar.gz
  ```
- これにより、ユーザーへの直接送信（SendUserFile）とgit専用ブランチ経由の両方で配布が完了している。
