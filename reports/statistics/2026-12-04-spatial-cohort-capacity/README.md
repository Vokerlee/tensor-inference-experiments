# Spatial packet capacity and weight programming controls

Five complete reports preserve the original native capture, a 45-observation
initial storage profile, a 55-observation profile adding direct 5/7-bit controls, and
independent audits of both profiles. Ten logical attachments have eight distinct
payloads: native operand, mode/statistic arrays, logs and derived comparisons.
Immutable local attachments use hardlinks; no model checkpoint was downloaded
or copied. The native operand already exists in the full-row accumulator capsule.

## Scope and pinned sources

The source is one retained ConvNeXtV2 Tiny MLP-output operand, 96×96×768, with a
valid N128 receiving panel. Fixed top-left64/72/80/88/96 crops are operand studies,
not five independent inputs or whole-network runs at five resolutions.

The initial profiler ran clean public source
`fcc70dab99eeb3c49727bc7832b257e7a7532889`; the augmented profile and both audits ran
`2c54dfc683ab6223d0fa95b4768cca9b04143c09`. All 45 common observations and 180 retained
arrays match exactly between profiles. The extra controls change neither old
codes nor old storage calculations. The source quantizer's 5/7-bit controls are
packed payloads decoded into INT8 products, not new multiplier modes.

Each profile sweeps five argument capacities, five result capacities, two
feedback word sizes and two RHS residency contracts per observation. The audits
independently check 10000 capacity plans, 48869 cohorts and 24480 recorded-cost
admission tiles. They do not rederive source-error metrics from floating values
or prove physical service rates.

## Reproduce

Verify this capsule from Git, then restore its evidence into a fresh directory:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-cohort-capacity
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-cohort-capacity --restore /tmp/spatial-cohort-restored
```

The restored paths retain their original location relative to the experiment
root. Put the retained `results/full-row-native-20261204` capture under that
root before reproducing, or use the existing identical local capture. No model
checkpoint, dataset download or network execution is needed. Use clean committed
sources and fresh output directories:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_cohort_capacity.py --capture results/full-row-native-20261204/report.json --output results/cohort-replay
.venv/bin/python scripts/audit_spatial_cohort_capacity.py --evidence results/cohort-replay/report.json --output results/cohort-replay-audit
```

The augmented source produces 55 observations/5500 plans. Pin the earlier source
to reproduce the initial 45-observation profile exactly. Seven new planner/audit
tests passed, followed by24 relevant tests after adding odd-bit controls.

## Contract and limitations

The mapping retains all K groups of a contiguous B4 source cohort and reserves
source data, directory, mode cache, RHS and encoder workspace in shared argument
storage. Dense M-indexed feedback and two inverse/output contexts reserve result
storage. Final FP32 outputs stream to backing after each output tile. FP16 state
is a counterfactual storage control: its numerical effects are not executed here.
One active RHS context separates argument retention from array reprogramming.

Adaptive modes wait for all K groups; fine8 staging, statistics and a key bank
remain charged. Chosen workspace is not an RTL minimum or an executed physical
pipeline. Source/decoder work, banks, ports, GRN readiness, physical weight setup,
inverse service and final-output drainage still require a service/energy model.
No CPU time, byte count or programming count is interpreted as hardware speed
or energy. The model's native capture resolution is not an accuracy benchmark.

Runs used1600 MiB caps,1300 MiB high limits, zero swap and two CPU threads.
Actual process peak RSS was 587488/667844 KiB; transient service memory counters
are not substituted for process RSS. Comparing against direct 5-bit is necessary:
some improvements relative to direct 6-bit also occur with simpler uniform precision.
