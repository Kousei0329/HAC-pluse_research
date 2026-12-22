# carl_db_l0.005_seed45_ckpt_2026-12.tar.gz (split parts)

Deep Blending (drjohnson, playroom) lambda=0.005, seed=45 CARL-GS checkpoints
(the version actually used in the main/appendix tables; request 8's lambda=0.005
DB checkpoints were the seed=42 version). For re-measuring Table 7's low-rate
point on the RTX 4070 Ti SUPER with the correct model.
See paper/results/codec_timing_2026-12/remote/ckpt_share_db_seed45_ja.md (on main) for details.

Reassemble:
```
cat carl_db_l0.005_seed45_ckpt_2026-12.tar.gz.part* > carl_db_l0.005_seed45_ckpt_2026-12.tar.gz
sha256sum carl_db_l0.005_seed45_ckpt_2026-12.tar.gz
```
Expected sha256: c5cbe08baa034d1523aa612fb34f03cf697749f685815f557ece0bfdffdb0aef
