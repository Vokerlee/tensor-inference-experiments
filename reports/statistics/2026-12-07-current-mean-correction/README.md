# Current-mean correction on pinned receivers

All12 predeclared LTX calls are preserved: blocks0/23/47,steps0/49,
attention-output/FFN-last projections, all256 captured rows/fullK/firstN128.
Each has eight A8/A9 baseline/source/weight/joint variants, FP32 and BF16
error summaries, per-row squared errors, identities and logical work.
Unmodified outputs byte-match both previous CUDA receiver baselines.

This adapts established mean-bypass ideas; it is not a complete CentriQ
reproduction, adaptive selector, target-chip benchmark or network-quality test.
No model or activation/output arrays are included. Verify compressed payloads
with `scripts/archive_statistics.py --verify --output` and this directory.
