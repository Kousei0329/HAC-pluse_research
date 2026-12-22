# 測定環境情報（remote, 2026-12-22）

本ディレクトリ（`paper/results/codec_timing_2026-12/remote/`）の46ジョブは、以下の環境で測定した。

- **GPU**: NVIDIA GeForce RTX 3090 × 2（本測定では GPU0 のみ使用、`CUDA_VISIBLE_DEVICES=0`）
- **GPUドライバ**: 570.158.01
- **CUDA (PyTorch側)**: 12.8
- **CPU**: Intel(R) Core(TM) i9-10900K CPU @ 3.70GHz（10コア20スレッド）

> **注意（重要）**: 依頼者側のPCのGPUは **NVIDIA GeForce RTX 4070 Ti SUPER** とのことだが、本PC（このセッションを実行しているマシン）のGPUは **NVIDIA GeForce RTX 3090** であり、異なる。したがって本結果の絶対的なエンコード/デコード時間・FPSは依頼者PCでの数値と直接比較できない可能性がある（GPUアーキテクチャ・VRAM容量・クロックが異なるため）。既存の `paper/results/codec_timing_2026-12/local/` および `local_shared_2026-12-20/` にある official HAC++ の結果（`gpu_before`/`gpu_after` フィールドに `NVIDIA GeForce RTX 4070 Ti SUPER` と記録されている）は依頼者PC側で測定されたものであり、本結果（CARL-GS, remote/）とはGPUが異なる点に留意して論文Table 7へ統合する必要がある。
