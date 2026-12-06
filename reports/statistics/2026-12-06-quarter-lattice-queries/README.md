# Shared quarter-lattice source query evidence

One complete report preserves every source/base/carrier/query identity and
both integer selector score/mode identities over336 existing SANA/LTX entries.
All29687808 source values match three direct queries (89063424 values checked);
247808 selector group decisions and their score/margin identities also match.
Only report identities, summary and log are retained. No source/candidate
array or checkpoint copy is added; local attachments use hardlinks.

## Reproduction

Use clean publicd569fa7393f4f95468c16e32f2d412ce23fdca14 with the existing
requirements-modern-models.txt environment, pinned engine submodule and
[matched source parent](../2026-12-06-microscale-generative-source/README.md).
Its original source containers remain regenerable hash-bound inputs.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_quarter_lattice_sources.py --parent results/microscale-generative-source-20261206/report.json --output results/quarter-query-replay
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-quarter-lattice-queries
```

The job used CPUQuota200%, MemoryMax1800M, MemoryHigh1500M and MemorySwapMax0;
peak RSS714916KiB. All111 affected tests passed, including every FP4 factor
midpoint and adjacent FP32 values, exhaustive finite BF16 bit patterns in three
admitted base domains, tail/zero/subnormal behavior and explicit rejection.

## Scope

The shared codec decodes FP32 bits into signed quarter-grid round-to-odd codes.
It preserves specified half-integer threshold queries; it does not recover the
original value for arbitrary vector or transform consumers. NumPy INT16 is not
packed10-bit traffic. The reference executes both graphs and borrows verified
base exponents from the direct control for comparison; it is not an implemented
complete single-decode hardware pipeline or an end-to-end changed-network run.
No CPU timing is target timing or energy. Final candidate evaluation/scoring,
metadata, source retention, ports and clocks still require accounting.
