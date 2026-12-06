# Sparse HIGH-activation correction executes exactly, with mixed quality controls

The [source-only opportunity](2026-12-06-adaptive-headroom.md) now has an executed
numerical reference. All five sparse-degree routes preserve the chosen frozen
operator, including historical h6 outputs. Smaller fixed headroom h1 substantially
reduces matrix work with little change in pooled operator error, but individual
layers can degrade by 15%. Neither result yet establishes full-network quality,
physical service feasibility or an energy improvement.

## Numerical contract

A source row contains K<=256 integer coefficients, each within symmetric32639.
It splits into a LOW INT8 row and HIGH INT8 row in radix256. The prepared weight
panel is INT8, with N<=128 outputs per physical panel. An ordinary LOW dot remains
on the array. HIGH rows with nonzero degree at most 1/2/4/8 use gathered weight
rows and scalar-times-vector accumulation; other HIGH rows retain an array dot.
Threshold zero is the ordinary dense-parts control. Selection uses current digit
degree, with no additional receiving matrix product or per-layer fitting.

HIGH products accumulate **unshifted** in FP32 before multiplication by256 and
one addition to LOW. Every INT8 product is an exact integer of magnitude<=2^14;
all HIGH partial sums have magnitude<=2^22. Scaling by256 is exact, and the final
addition matches casting the exact INT32 group product to FP32 once. This uses
the existing FP32 result interface rather than a new INT64 output. Adding scaled
HIGH terms individually into LOW can round prematurely; an adversarial test
demonstrates the lost integer unit.

The usual source exponent, prepared W8 scale, ordered K accumulation, FP32
inverse and bias remain unchanged. Arrays and sparse lists are offline reference
storage; this executor is not a finite-memory hardware schedule. The stated
rounding contract must be checked separately for custom or analog arithmetic.

## Executed coverage

The same48 frozen SANA DC-AE operators use cached weights and original captured
inputs. Four fixed headrooms h0/h1/h2/h6 each execute five degree thresholds.
Every group result agrees with an independent binary64 integer-dot oracle after
the one FP32 cast. All thresholds agree on final outputs; every h6 group and
final output matches the historical record. All earlier projected route counts
also match the executor.

Independent replay imports no new source encoder, headroom selector or sparse
executor. It reconstructs every coarse source code/exponent, normalization,
integer product, route ledger and per-region error. It shares the old frozen
loader, prepared-W8 convention and fixed inverse, whose identities are checked
against the historical h6 records. Coverage is1,520 group/route checks and
707,788,800 FP32 group-output comparisons. Full-network execution is not included.

## Operator error and strong controls

Relative L2 pools squared output errors and reference energy across24 operators
within each input. Matrix vectors below are modeled obligations with actual
N128 panel multiplicity, not GPU calls or target cycles.

| Source control | Pooled operator relative L2, input0 /1 | Matrix vectors before sparse correction |
|---|---:|---:|
| h6 |0.017036 /0.016482|172771 /177542|
| h2 |0.017038 /0.016484|161755 /167029|
| h1 |0.017068 /0.016518|144209 /147189|
| h0 |0.017615 /0.017131|118952 /119043|
| Original-source post-transform A8W8 |0.018390 /0.017366|110912 /110912|
| Inherited BF16 |0.001819 /0.001636|Not assigned by this experiment|

The smaller h1 pooled error change is about0.2% relative to h6, but its worst
individual layer grows by15.09%/14.84%. The h2 worst ratios are1.0333/1.0357;
h0 reaches1.7517/1.7297. Compared with original-source A8W8, h0 improves only
3 of24 layers in each input despite its better pooled error. The corresponding
counts are15/14 for h1,18/20 for h2 and19/20 for h6. All layer-wise ratios are
preserved; pooled averages must not hide these counterexamples.

The strong floating producer-transform/exact-dyadic path has the same h6 codes
and work, as established in the
[earlier matched controls](2026-12-05-producer-exact-winograd.md). Sparse execution
is not an advantage exclusive to integer input transforms. The original-source
single-Q8 array path also remains a stronger work baseline than a fixed large
post-transform quantizer.

## Exact work substitution and its additional service

Each pair below is matrix vectors / padded N128 vector correction steps.
All threshold choices within a fixed h preserve the same operator output.

| Headroom and maximum degree | Input0 | Input1 |
|---|---:|---:|
| h6, degree1 |159138 /13633|165445 /12097|
| h6, degree2 |149039 /33831|155627 /31733|
| h1, degree1 |130783 /13426|132952 /14237|
| h1, degree2 |124040 /26912|125287 /29567|
| h1, degree4 |118095 /46883|118475 /52581|
| h1, degree8 |114205 /70723|114373 /77571|

For unchanged h6, degree1 removes7.89%/6.81% of matrix-vector obligations. Its
coefficients all have magnitude<=2 in these samples, permitting sign/shift/add
implementations. Generic future rows still need coefficient guards or a general
scalar multiplication/dense fallback. A coefficient range observed in two inputs
is not a universal bound.

Each sparse step requires a padded128-byte W8 row read and128 scalar operations.
For h6/degree1 those reads total1745024/1548416 bytes. Count/index/coefficient
packets, conversions, partial registers, physical burst size and queue service
remain additional. Removed array traffic is on different edges:256-byte LHS and
512-byte result per replaced vector. These bytes cannot simply be subtracted as
energy. The VPU already performs inverse/scaling/accumulation work; spare service
and memory access cannot be assumed. No end-to-end speedup is inferred.

A zero-aware array is also a necessary control: sparse HIGH rows may already
disable most multipliers. A removed matrix vector must not be priced as32768
fully active MACs. Internal partial-sum forwarding and register activity can
still matter, depending on the physical topology and nonzero positions. Another
strong control merges LOW/HIGH inside the output block before the FP32 port,
avoiding a separate HIGH result transfer. Sparse descriptor injection near the
array is a further alternative to the VPU's additional W8 row read. These
unimplemented controls may materially reduce or eliminate the apparent benefit.

Even h1/degree2 still uses more matrix vectors than the strong single-Q8 control.
Its potential benefit must include frontend arithmetic, source representation,
weight retention and actual VPU service, all under the same accuracy requirement.
The [three-way representation study](2026-12-06-representation-costs.md) supplies
conditional memory controls but does not yet include this correction schedule.

## What this evidence changes

Sparse HIGH-activation substitution is numerically valid for the specified
FP32 contract; the unknowns are now physical cost and useful coverage. Fixed h1
deserves further evaluation, but its pooled error alone cannot select a policy.
The next strong control is the same sparse executor applied to existing wider
**post-transform** activation quantizers, which may improve precision without
producer-input error. A cheaper source-header controller still needs comparison
with those alternatives. Final-network intervention remains necessary for any
changed quantization policy.

The decomposition and sparse outlier operations are established ideas; this
result is not a novelty claim. A useful runtime rule must improve a complete
quality/resource comparison against strong controls, rather than only reduce
one part of an expensive baseline.

Public executor/probe source `3d08f73d` completes in19.58 CPU seconds at803252 KiB
RSS; independent audit `cb7b3417` takes17.39 seconds at847308 KiB. Both use bounded
two-thread CPU execution and cached inputs, with no downloads. CPU durations are
not target runtimes. Nine executor/audit tests pass, including signed extremes,
panel tails, zero banks and cancellation. The
[complete capsule](statistics/2026-12-06-activation-high-correction/README.md)
retains all statistics, hashes, layer counterexamples and execution logs.
