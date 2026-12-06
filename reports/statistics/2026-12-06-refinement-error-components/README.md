# Four selected refinement regressions: finite error components

Preserves both complete reports, four compact per-region NPZ attachments and two
logs. Immutable result attachments use hardlinks locally. No checkpoint, operand
or full output tensor is copied. Cases were selected after observing regressions;
these are development diagnostics, not an unseen task-quality evaluation.

## Reproduction

Use the source revisions and source hashes in the respective archived reports.
Restore the parent [prefix evidence](../2026-12-06-prefix-refinement/README.md)
and its pinned frozen inputs first. From a clean source tree and existing local
checkpoint/cache, with fresh output directories:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_refinement_error_components.py --source results/prefix-refinement-20261206/report.json --audit results/prefix-refinement-audit-20261206/report.json --output results/refinement-error-components-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_refinement_error_components.py --source results/refinement-error-components-replay/report.json --output results/refinement-error-components-replay-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-06-refinement-error-components
```

Runs used two CPUs, MemoryMax1800M/MemoryHigh1500M/MemorySwapMax0. Process times
and reference products are diagnostic costs, not target energy or controller work.
The shared historical source grids, W8 preparation, loader and inverse remain
explicit limitations of the otherwise separate replay and component reductions.
