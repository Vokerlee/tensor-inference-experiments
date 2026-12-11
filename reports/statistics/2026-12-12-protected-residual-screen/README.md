# Complete generic, protected and preparation evidence

`evidence.zip` contains eight case NPZ files, report.json and audit.json.
It retains both bases, full error singular values, protected and residual
energies, all fixed-policy/risk/tolerance decisions, geometry/served flags,
and all six preparation cost scenarios. `manifest.json` binds every member
and parent capsule; `runner.json` binds the immutable source and hosted limits.

Protected energies are ideal paid query answers, not implemented native
adjoints. Scalar gates, served kernels, complete schedules, final task quality
and energy remain unvalidated. No new model, weight, capture or bank was used.

`run-log.json.gz` reconstructs the final exact log using the recorded helper:

```sh
python scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-protected-residual-screen/run-log.json.gz \
    reports/statistics/2026-12-12-protected-residual-screen/evidence.zip \
    /tmp/protected-residual-screen.log
```

The initial nominal and column-only controls retain their complete logs,
including their embedded complete result capsules, in `nominal-control.log.gz`
and `column-control.log.gz`. The missing-checkout collection failure is retained
in `missing-checkout.log.gz/json`; the module was added before final validation.
`initial-member-comparison.json` records byte-level agreement and differences:
all initial decision and nominal cost arrays match, while some floating
factorization/energy arrays differ and were independently checked in both runs.
Do not claim universal bit identity for those floating arrays.
