# Common output-panel queries: lower revisit cost, insufficient global caps

Querying N128 output blocks has a more favorable weight-programming scenario
than revisiting all weights for selected input rows. The primary available-cap
rule nevertheless fails: its six-group unweighted SANA issue index is **1.05797**.
The favorable controls use output-error information obtained from complete
products and remain unpaid oracles. This screen establishes an opportunity and
a missing-information boundary, not a practical energy improvement.

## Executed evidence

[Hosted run 48860033720](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48860033720)
completed at source `574627246ed3ee1bf50d8e80d99f1dd7184a5c8c`, tag
`snapshot/column-query-padded-2026-12-11`. Eight tests passed without warnings.
Independent replay covered 29,568 prefix decisions,260,188 counter values and
all 21,560 RNE5% subset controls. The [complete final capsule](statistics/2026-12-11-column-query-screen/)
is 66,791 bytes. It retains all cases, candidates, panels, orders and controls.

No new weights, neural inference, model or random observation banks were used.
The same eight saved groups and 32 fixed candidates supply inherited FP64
reference/candidate outputs. Two ConvNeXt groups have shape128x768x192; six
SANA groups have shape16x2880x1152. SANA original M1024 is verified, but only
one selected16-row group has numerical data. The other 63 groups are not cloned
or treated as observed workload frequencies. Conv original M remains unknown.

These are FP64 opportunity diagnostics. Neither actual served kernel arithmetic,
outward finite norm/gate evaluation, full-network quality nor physical energy
is established by this campaign. The proposed low price uses K256 versus BF16
K128 issue demand; it does not establish an existing INT8 execution mode.

## Fixed query batches and useful outputs

A query computes BOTH high/reference and low/candidate outputs for one whole
N128 panel. Both versions are cached. After a successful quality gate, queried
low outputs are reused and remaining output panels run low. Otherwise the high
outputs are reused and remaining panels run high. For P output panels, h queried
panels and low/high issue ratio lambda, the issue-only prices are

`accepted = lambda+h/P`, `rejected = 1+lambda*h/P`.

For SANA, P9 and lambda12/23 leave h1..4 strictly profitable before other costs.
For Conv, P2 and lambda1/2 leave no profitable positive panel query. The portable
geometry rule therefore switches its observation off before statistics/query
work. Costs of 1 at unprofitable counts mean this early OFF rule, not free
execution of a complete paired product. Raw unfiltered costs are also retained.

Primary: RNE,5% tolerance, available integer-L1 global cap, fixed first output
panel and queried-only reference denominator. All counts1..P, four tolerances,
four candidates, seven cap types, two orders and both denominator controls are
saved. The second order is an explicitly unpaid best-certificate oracle.

## Common panel sets are part of the schedule

The declared whole-call weight-reuse scenario requires a **common queried panel
set** across the original groups. The fixed first-panel rule provides one.
For the oracle control, a set favorable to the saved group is hypothetically
held common for the invocation. This is not a real selector and does not claim
that the unknown groups independently obtain their own free optimal sets.
A separate test rejects that unsupported reuse assumption.

Queried weights and remaining output weights are disjoint. In a homogeneous
call, the extra programming is the second format of queried weights. A mixed
completion may also program both formats of remaining panels. The strong
reference baseline programs weights once and reuses them across the original M.
The saved-group allocation gives lower/upper scenarios for unknown other groups,
not a measured complete-call distribution or a universal optimal schedule.

## Quality gate and cap controls

Let e_j and y_j be the squared candidate/reference error and reference energy
in output panel j. For panel-wise caps u_j, querying S gives

`U(S) = sum_queried e_j + sum_unqueried u_j`,
`L(S) = sum_queried y_j`.

`L>0` and `U<=epsilon²L` are sufficient under simultaneous valid caps and
conservative arithmetic. For a known complete global cap C, the total cap stays
C while some panels remain; only when every panel is computed can the actual
complete error replace it. The implementation never divides C uniformly among
panels. Applying a complete-operator norm separately to each panel is retained
as a valid algebraic but looser comparison. Source/gate arithmetic and legacy
metadata still have the explicitly diagnostic FP64 scope.

The seven controls are integer-L1/Gershgorin/spectral complete caps, integer-L1/
Gershgorin per-panel caps, maximum actual panel error and exact actual panel
error. Numerical spectral metadata and both output-error controls are unpaid
oracles. Reference norms are either acquired from queried panels or supplied
for free as another oracle control.

For a decomposable cap, the best equal-cost query order sorts the gains
`u_j-e_j+epsilon²y_j`; positive-reference panels receive tie priority. For a
constant complete cap it sorts reference energy. Every RNE5% panel subset was
enumerated independently to validate oracle feasibility at each cardinality.
Neither oracle ranking is a proposed free runtime operation.

## Results

The available complete caps and numerical spectral total control require all
nine SANA panels at 5%, even in the best order. The per-panel norm controls also
fail in the profitable window. At all panels the actual complete error can be
measured, but the complete paired execution has already lost the issue window.
This excludes another rearrangement of these same fixed caps on these cases.

Output-error oracle minimum query counts are:

| SANA group | Maximum-error first order | Maximum-error best order | Exact-error first order | Exact-error best order |
|---|---:|---:|---:|---:|
|02|1|1|1|1|
|03|3|3|3|3|
|04|4|3|4|2|
|05|1|1|1|1|
|06|3|3|3|3|
|07|2|1|2|1|

The first-panel exact/max-error oracle has unweighted issue index0.916264;
the exact-error best-set oracle reaches 0.845411. These favorable controls require
complete error information and do not demonstrate an implemented algorithm.

## Complete K tiles, transfers and capacity

The final programming scenario pays full reduction tiles. SANA K2880 pads to
2944 at K128 and 3072 at K256. Its logical BF16 weight view is 6,635,520 bytes;
N/K-padded declared views are 6,782,976 high and 7,077,888 low. Both formats are
priced as the declared BF16-view transfer model; no narrower weight-storage
saving is silently credited to activation quantization. Actual RHS encoding,
port rates and the energy per byte remain unspecified.

Relative to one high pass, homogeneous high completion owns the low query-panel
payload. Homogeneous low completion also pays the low/high full-tile payload
difference. Mixed completion can own an additional low view of all panels.
The valid-K-only payload scenario remains in every NPZ as a separate control.

For the first-panel exact-error control averaged over the six saved groups:

| Program price w | Extra tile setup price | Conditional paid index |
|---:|---:|---:|
|0|0|0.91626|
|0.1|0|0.91787–0.92931|
|0.1|128|0.92512–0.99452|
|1|0|0.93237–1.04670|

w prices a PE-program byte relative to one LHS byte. Setup prices are explicit
cycle-equivalent sensitivities per extra tile event. They are not chip timing
measurements. The tighter best-set oracle at w1/setup0 gives0.86232–0.97585,
under its same hypothetical common-set condition. All remaining vector/statistic
prices are still unassigned, so no energy-saving claim follows.

The final shared-argument reservation is 929,792 bytes, including padded source
and coefficient views. One query-panel result reservation is 1,048,576 bytes;
queried full-output copies spill panel by panel into 64MiB general on-chip memory.
All recorded batches satisfy the stated 2MiB argument/result and 64MiB general
capacity limits. These are buffer/loop witnesses, not bank-port schedules.

Source payload reads, generated zero-padding writes, quantizer/norm work,
coefficient loads and 128-FP32 returns are separate counters. The independent
replay verifies that source payload plus generated padding equals the issued
256-byte LHS vectors. For a single accepted SANA query panel, generated source
padding is 29,696 bytes. Padding is not free just because it has no signal energy.

## Interpretation and reproduction

The result separates two restrictions: output queries can reduce weight revisit
cost, while an unchanged global error cap can still prevent any useful decision.
A practical continuation needs different error information, rather than a fitted
panel count. A progress-dependent bound for the uncomputed operator is one
mechanism worth a separate test. Classical norm/decomposition identities or
unpaid oracle results alone establish neither novelty nor practical benefit.
The earlier [row-query screen](2026-12-11-useful-row-queries.md) remains the
matched comparison for its own different schedule and certificate.

Reproduce mode `column_queries` at the immutable source SHA on the bounded
standard hosted workflow. Exact NumPy/test pins come from owning requirements;
no transient-weight cache is used. Hosted producer/auditor times 0.58/1.48 s and
peak RSS 64,500/63,476 KiB are reproduction costs only. No local numerical job ran.

The earlier valid-K run 48857887419 also passed. Its complete log/capsule and
source identities are retained as valid-k-control.log.gz/json. Final quality
array members are byte-identical across both runs; only resource/padding data
and provenance changed. The final capsule preserves both programming controls.
