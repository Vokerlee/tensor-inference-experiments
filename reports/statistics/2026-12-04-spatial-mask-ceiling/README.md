# Spatial mask ceiling on an existing native source

One complete report, per-tile choices and Pareto bounds, all32768 static mask
costs, aligned source-error bounds, selected masks and execution log are
preserved. The native fine codes/exponents remain a hashed dependency in the
[existing packet capsule](../2026-12-04-spatial-source-packets/README.md), rather
than another copy. No new model execution or data download.

Executed clean public source: `99c43a7ade9c77f000a5b8fa24dc840d7aacc284`.
The captured source contains49 complete B4 tiles with K768 (three K256 groups),
protected LL and the same tolerance exponent4. Retained rows stay fine8;
only row omission consumes the diagnostic budget. All work ratios are
hypothetical matrix/add weights, never energy coefficients.

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-mask-ceiling
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-mask-ceiling --restore /tmp/spatial-mask-restored
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_mask_ceiling.py --packet-evidence results/spatial-source-packets-20261204/report.json --output results/spatial-mask-replay
```

Restore parent evidence first and use a fresh output directory. The report
records the source hashes, parent digests, all feasible-count statistics and
process RSS (52,348KiB); the job used a500MiB cap, swap disabled and two CPUs.
Full-support/LL-only checks passed. An additional verification recomputed
all32768 mask costs using the inverse compiler,2352 cell norm alignments using
Python integers, and343 optimum scores using a separate subset recurrence.
Public refactoring also preserved every private pilot array exactly.

This is an offline ceiling, not a practical mask solver, full-network quality
result, source-packet size result, or measured hardware benefit. Sorting and
controller costs are not included. Interpretation is in the
[receiver follow-up](../../2026-12-04-spatial-integer-resources.md).
