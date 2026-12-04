# Source compression can change weight reuse, but direct 5-bit weakens the case

Ordered Haar modes can enlarge a source cohort enough to reduce weight-block
programming relative to direct 6-bit. This is a real interaction in the specified
storage contract. A simpler direct 5-bit control also achieves the highlighted
crossing, with lower local source error. The crossing alone therefore does not
establish an advantage for the adaptive representation.

## Retained operand and mapping

One native ConvNeXtV2 Tiny MLP-output source has shape 96×96×768. Five fixed
64/72/80/88/96 top-left crops retain its actual activations; these are neither
independent samples nor whole-model executions at new resolutions. A valid
N128 panel and K256 blocks define the counterfactual receiving operation.
No extra matrix multiplication or new network execution selects these modes.

Each contiguous B4 cohort retains all its K groups in shared argument storage.
Source arena, directory, mode cache, resident W8 blocks and encoder workspace
all consume that budget. Dense M-indexed partial state and receiver workspace
consume the result budget. Omitted coefficient rows do not shrink the dense
state allocation. Final FP32 outputs stream to backing after each output tile;
retaining an entire expanded output would require a different capacity model.

The array has one active RHS context. Retaining all three weight groups in
argument memory avoids repeated backing fetches, but switching that active
context still programs the array. A one-group resident contract instead reloads
each switched block. These edges must not be conflated.

Both direct and adaptive paths reserve two FP32 B4/K256 working tiles. Adaptive
paths additionally retain a complete fine8 tile, its exponents, three uint64
statistics per row/group and a key bank before all-K mode admission. The chosen
encoder workspace is 32768 B direct and 46592–46720 B adaptive. Receiver workspace
is 16384 B direct versus 57344 B adaptive: two output tiles or two conservative
folded-inverse allocations. These are explicit allocations, not RTL minima,
measured source service or free hardware.

## Illustrative capacity crossing and stronger control

The table uses separate 2 MiB argument/result budgets, FP32 feedback, one resident
K-weight block and final-output drainage. Source bytes include the concrete
packet/directory or continuous direct-strip layout and per-cohort alignment.
Relative MSE is squared source reconstruction error divided by original source
energy; it is not receiving-output or classification error.

| Crop | Representation | Matrix rows | Source B | Source relative MSE | Cohorts | Weight programs |
|---|---|---:|---:|---:|---:|---:|
| 88 | direct-pot6 | 7744 | 4507008 | 0.010369 | 3 | 9 |
| 88 | direct-pot5 | 7744 | 3763584 | 0.048109 | 2 | 6 |
| 88 | haar-t4-ascending | 5636 | 3558848 | 0.062709 | 2 | 6 |
| 88 | haar-t6-ascending | 7133 | 4854912 | 0.016042 | 3 | 9 |
| 96 | direct-pot6 | 9216 | 5363712 | 0.010463 | 3 | 9 |
| 96 | direct-pot5 | 9216 | 4478976 | 0.048574 | 3 | 9 |
| 96 | haar-t4-ascending | 6794 | 4301440 | 0.062714 | 3 | 9 |
| 96 | haar-t6-ascending | 8534 | 5794624 | 0.016041 | 3 | 9 |

At 88, ordered t4 removes 27.22% of receiving rows relative to dense direct paths.
Its source is 5.44% smaller than direct 5-bit, but source relative MSE is about 30.3%
higher. Both use two cohorts and six weight programs. At 96, both use three
cohorts/nine programs: dense result capacity prevents another crossing.
Additional inverse and observation work remains charged as work/storage
inventories, not converted into physical energy.

Direct5/7 are uniformly packed source payloads decoded into existing INT8
products. They do not assume a special 5/7-bit multiplier or increased matrix
throughput. Their physical unpacking cost is also unmeasured. Excluding them
merely because adaptive packet headers expose0/4/6/8 would weaken the baseline.

## Full capacity sweep

Each comparison below covers 500 matched contracts: five overlapping crops,
five argument budgets, five result budgets, two feedback word sizes and two
RHS residency choices. Capacities range from 0.5 to 3 MiB. The counts describe this
chosen grid, not a probability of success or independent workload coverage.
The FP16-feedback cases are storage controls; their numerical effect was not
executed in this operand study.

| Baseline | Adaptive case | Fewer cohorts | Same | More cohorts |
|---|---|---:|---:|---:|
| direct-pot5 | haar-t4-fixed | 0 | 292 | 208 |
| direct-pot5 | haar-t4-ascending | 28 | 431 | 41 |
| direct-pot5 | haar-t4-leading-bit | 2 | 431 | 67 |
| direct-pot5 | haar-t6-ascending | 0 | 221 | 279 |
| direct-pot6 | haar-t4-fixed | 36 | 428 | 36 |
| direct-pot6 | haar-t4-ascending | 233 | 231 | 36 |
| direct-pot6 | haar-t4-leading-bit | 200 | 264 | 36 |
| direct-pot6 | haar-t6-ascending | 0 | 331 | 169 |

Exact ordering therefore has 28 lower-cohort cases relative to direct 5-bit, rather
than 233 relative to direct 6-bit. It also has 41 higher-cohort cases. Leading-bit
ordering has only two lower-cohort cases relative to direct 5-bit. Stricter t6 never
reduces the cohort count against either baseline here. At 96 its representation
is 8.03% larger than direct 6-bit despite removing some receiving rows. Smaller local
error budgets can erase the compression advantage; matrix issues, inverse work
and data movement still need separate accounting.

## Verification and interpretation

The initial 45-observation profile and augmented 55-observation profile preserve
all common scientific records exactly and 180 arrays byte for byte. Independent
audits, without planner/encoder imports, check 10000 capacity plans, 48869 cohorts
and 24480 recorded-cost admission tiles. They rederive concrete lengths, memory
reservations, maximal contiguous cuts and weight-edge counts. Source-error
metrics and original floating/code statistics are not independently rederived
by these audits. Twenty-four relevant tests pass after adding odd-bit controls,
including independent quantizer and partition checks.

The [earlier whole-model check](2026-12-04-spatial-ordering.md) remains essential:
ordered t4 gave 168 correct answers on the prespecified 200 inputs, versus 174 for
direct 6-bit. Direct5 task quality has not been measured. Neither a source certificate
nor local source MSE establishes equal neural-network quality.

This supports a conditional component study, not a selected always-on
optimization: useful physical savings require an acceptable task-quality point
and enough receiving/memory benefit to repay source statistics, transformation,
unpacking, inverse and output service. Codec capacity and weight reuse are known
mapping concerns; this ledger alone is not a new inference algorithm. It gives
no measured hardware speed, energy, bank feasibility or photonic-backend result.

All reports, native input, mode arrays, logs and derived tables are in the
[evidence capsule](statistics/2026-12-04-spatial-cohort-capacity/README.md).
