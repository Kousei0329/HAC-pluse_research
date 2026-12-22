# Deep Blending λ=0.005（seed=45）CARL-GSチェックポイント追加共有レポート（2026-12-23）

依頼9：依頼8で共有した20個のうち、DBのλ=0.005（2個）はseed=42版だった。主表・付録表のDBのλ=0.005はseed=45で学習し直した版（`carl_full_mid3_4scenes_seed45check`）の値のため、その2個を追加共有する。学習・評価・計測は行っていない。

対象は以下の2ディレクトリのみ（重複候補なし。`carl_full_mid3_4scenes_seed45check`以下に該当シーン×λ=0.005は各1個ずつのみ存在することを確認済み）：
- `outputs/experiments/carl_full_mid3_4scenes_seed45check/db/drjohnson/lambda_0.005`
- `outputs/experiments/carl_full_mid3_4scenes_seed45check/db/playroom/lambda_0.005`

## 1. 確認事項

| scene | seed（outputs.log/cfg_args） | input_dim | has_gate | テストPSNR（outputs.logの生eval） | 期待値 | 一致 |
|---|---|---|---|---|---|---|
| drjohnson | 45 | 194 | True | 29.375371 (≈29.38) | 約29.38 | 一致 |
| playroom | 45 | 194 | True | 30.417225 (≈30.42) | 約30.42 | 一致 |

補足：`outputs.log`末尾の `PSNR : XX.XX` 行（drjohnson 29.3203、playroom 30.2510）は`quant_eval_int8.json`のINT8量子化後PSNRであり、上表の生eval（fp32レンダリング）のテストPSNRとは別の指標。主表の値と比較すべきは生eval値（29.375 / 30.417）であり、こちらが依頼で示された約29.38 / 約30.42と一致する。

欠落ファイル：両シーンとも0件（`cfg_args`, `outputs.log`, `cameras.json`, `reno_adapted.pt`, `bitstreams/`, `point_cloud/iteration_30000/`すべて存在）。最後（唯一）のiterationは両シーンとも`iteration_30000`。

## 2. source_path（cfg_args）

| scene | source_path |
|---|---|
| drjohnson | `/workspace/data/db/drjohnson` |
| playroom | `/workspace/data/db/playroom` |

## 3. tar.gzのサイズ・sha256・分割

- ファイル: `carl_db_l0.005_seed45_ckpt_2026-12.tar.gz`
- サイズ: 31,913,240 bytes（約30.4 MiB）
- sha256: `c5cbe08baa034d1523aa612fb34f03cf697749f685815f557ece0bfdffdb0aef`
- 25MiBを超えるため `split -b 25M -d -a 2` で2分割（`part00`: 25.0 MiB, `part01`: 5.4 MiB）。
- tarball内の内容確認済み：`checkpoint.pth` 2件、`point_cloud.ply` 2件、`test/`・`train/`・`input.ply` は0件。

## 4. 渡した方法

依頼8と同じ方式（git専用ブランチ経由）で渡した。

- 新規ブランチ `ckpt/db-seed45-2026-12` を作成し、分割パート（`part00`, `part01`）と `README.md`（結合コマンド・sha256記載）を `ckpt_share/carl_db_l0.005_seed45_ckpt_2026-12/` に配置してコミット・push済み（コミット `8dec3e9`）。
- mainブランチの履歴にはバイナリを含めていない。

依頼者PC側での受け取り手順：
```
git fetch origin ckpt/db-seed45-2026-12
git checkout ckpt/db-seed45-2026-12 -- ckpt_share/carl_db_l0.005_seed45_ckpt_2026-12/
cd ckpt_share/carl_db_l0.005_seed45_ckpt_2026-12
cat carl_db_l0.005_seed45_ckpt_2026-12.tar.gz.part* > carl_db_l0.005_seed45_ckpt_2026-12.tar.gz
sha256sum carl_db_l0.005_seed45_ckpt_2026-12.tar.gz   # c5cbe08baa034d1523aa612fb34f03cf697749f685815f557ece0bfdffdb0aef と一致確認
tar -xzf carl_db_l0.005_seed45_ckpt_2026-12.tar.gz
```

元のチェックポイントディレクトリ（`outputs/experiments/carl_full_mid3_4scenes_seed45check/`）は変更していない。
