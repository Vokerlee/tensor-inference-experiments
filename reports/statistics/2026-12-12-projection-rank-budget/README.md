# Complete reconstruction-information rank budgets

See [the interpretation](../../2026-12-12-projection-rank-budget.md).

`evidence.zip` retains `report.json` and independent `audit.json`. All sixteen
linear-spectrum readouts include exact traces, largest eigenvalues, stable
ranks, rank-two tails and minimum arbitrary ranks for strict trace improvement.
The [immutable parent](../2026-12-11-full-operator-geometry/) supplies the
original complete spectra and identities; they are not duplicated here.
`manifest.json` binds both members, source and parent capsule.

Run 48927019536 / job 150479877432 passed five tests and independent complete
replay at `b928cf610a1a704f0d0737cd9a32021cf9a1264c`; source tag
`snapshot/projection-rank-budget-2026-12-12` retains that source.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-projection-rank-budget/hosted-log.json.gz \
    reports/statistics/2026-12-12-projection-rank-budget/evidence.zip \
    /tmp/projection-rank-budget.log
```

These are exact readouts of numerical parent spectra, not actual-operator
spectral enclosures, measured neural errors or target-chip performance.
