# Spatial inverse costs and matched full-network integer arithmetic

## Result

The spatial precision receiver now has a CPU INT8/INT32 numerical reference,
rather than only products of reconstructed FP32 operands. On100 fixed cached
ConvNeXtV2 Tiny inputs, explicit and normalization-folded inverse variants have
byte-identical logits, modes and certificate arrays. Folding removes207,335,712
valid-channel scalar half operations without changing358,739,904 inverse
add/subtract operations. This is observed numerical equivalence in the checked
domain, not a universal floating-point theorem.

The matched integer `energy-t4` case removes8.489% of whole-model mathematical
matrix/convolution MACs. It has80 correct predictions, as does direct POT6;
their native agreements are94 and97 respectively. There is no established
accuracy, hardware-energy or end-to-end speed advantage.

A constructive receiver schedule exposes the implementation gate: on input0,
two inverse vector lanes and two block buffers reduce abstract service ticks
by1.925%; four lanes reduce them by3.644%. One buffer or one lane loses against
the declared dense pipeline. These ticks are neither measured nor predicted
target cycles. Dedicated arithmetic, register ports, source/decode service and
banks remain costs.

All raw evidence and execution sources are indexed in the
[verified capsule](statistics/2026-12-04-spatial-integer-resources/README.md).
The earlier [spatial quality](2026-12-04-spatial-precision.md) and
[wire study](2026-12-04-spatial-source-packets.md) retain their original scope.

## Arithmetic and normalization

For each current retained coefficient row, signed4/6/8 codes expand into the
same signed8 dot contract. Each K256 group produces an exact INT32 partial;
256 signed8 products have absolute sum at most2^22, so conversion to FP32 is
exact. The partial is multiplied by its prepared per-output-channel W8 step,
rescaled by the current activation POT exponent, and added in K-group order
using FP32. The inverse precedes bias. Real incomplete spatial edges use direct8
from their original source values; no artificial spatial padding is skipped.

Known scaled-transform algebra removes inverse half nodes. Let L_i be the
number of inverse normalization levels for coefficient row i. For B4 it is2
in the leading2x2 coefficients and1 elsewhere. An unscaled butterfly accepts
products multiplied by2^-L_i. The existing partial rescale therefore uses
`e_A - L_i`; source/weight codes, integer dots, row modes and packet bytes stay
the same. The source budget still concerns normalized coefficients. Forward
source normalization remains explicit; its work is not silently removed.

Folding is an essential known comparator, not a new contribution. See
[HaTQ](https://arxiv.org/html/2608.01653v1) for normalization absorbed into adjacent
scales and [Marchand's technical description](https://patents.google.com/patent/US6236761B1/en)
for pipelined Haar hardware. Generic input-dependent sparse inverse execution
also predates this study: [Fernandez and Ortega](https://sipi.usc.edu/~ortega/Papers/asilomar98_paul.pdf).

Finite inputs alone do not ensure bit identity: prehalving two smallest-positive
FP32 values can erase a sum that survives add-then-half. The test suite retains
this counterexample. The integer reference diagnoses nonfinite/subnormal values
and rescale underflow to zero; these expensive CPU diagnostics are not a cheap
hardware guard. Whole-model equality below is empirical, not a proof over all
supported IEEE754 or device-specific arithmetic.

## Matched100-input quality and policy evidence

All18 MLP output projections change, covering46.7037% of matrix/convolution
mathematical MACs. Other operations retain native FP32 behavior. The100 inputs
are the same ten/class at offset30 used before, not a new disjoint holdout after
this analysis. No calibration or new model/data download. MB is decimal10^6B.

| Integer case | Correct /100 | Native agreement /100 | Logit relative L2 | Whole MACs removed | Logical source code MB |
|---|---:|---:|---:|---:|---:|
| Native |79|100|0|0%|—|
| Direct POT8 |79|100|0.02856|0%|858.010|
| Direct POT6 |80|97|0.12691|0%|643.507|
| Haar energy-t4, explicit inverse |80|94|0.22252|8.489%|595.082|
| Haar energy-t4, folded inverse |80|94|0.22252|8.489%|595.082|

The pair audit checks7204 saved arrays byte for byte: both native outputs and
all energy logits/labels, widths and source-certificate statistics. The1800
energy call records also match except for half-operation counters. A separate
artifact auditor rederives prepared weights from the pinned checkpoint,
metrics,7200 total receiver calls,163800 budget records and integer operation
inventories without importing the policy, wrapper or inverse compiler.
It does not independently replay hidden model activations.

The older reconstructed-product oracle is a distinct arithmetic experiment.
On the same fixed local source, its inverse outputs differ from grouped-integer
outputs by relative L2 of3.24e-7. The full-network energy trajectories differ
in31,356 of1,310,400 row modes (2.393%) and3.075% relative logit L2. First-receiver
modes are identical; later layers differ. This comparison does not isolate a
single causal operator or establish a universal amplification law. It shows why
local arithmetic comparison, subsequent quantization/control decisions and
final model quality need separate checks. Reusing the old quality result as
proof for another product arithmetic would be unjustified.

## Safe partial-state and inverse execution

The inverse program is compiled only from row-presence bits. It removes
structural-zero arithmetic and reuses equal expressions within each2x2 cell;
it does not inspect receiver products. With a protected LL coefficient and
k present detail children, the chosen cell program uses[0,2,6,8] add/subtract
nodes for k=0,1,2,3. Explicit normalization adds[1,2,4,4] half nodes. This is a
constructive program cost, not a proof of globally minimal arithmetic.

Final outputs remain dense. A globally compacted R-row partial state cannot
simply expand in place into M outputs: it may overwrite unread future blocks.
The schedule reserves dense-index M state, accesses only retained partials,
and consumes all old partials of a block before writing its final outputs.
Two buffers permit overlap, with a conservative bound retaining all inverse
intermediate registers. No R-based capacity reduction is claimed.

The declared resources independently issue one matrix input vector, one old
partial read and one final write per service tick. A shared partial pipeline
has latency2 and throughput1; an output-bias pipeline is separate. A dedicated
inverse pool has Q vector lanes, each with initiation interval1 and declared
operation latency d. One block at a time occupies that pool. K epochs and N128
panels drain; weight setup is0 in this sweep, with one programming event per
K group/panel and no claimed RHS-programming saving. Source/decoder readiness
is assumed; this is not a causal producer/bank implementation.

## Matched integer-mode work and queue controls

Across all100 integer trajectories, dense physical matrix vector issues are
7,526,400 versus6,098,548 retained. The folded inverse adds3,479,376 N128 vector
add/subtract operations. If a common vector ALU performs fused partial rescale-
add and bias, total candidate work is11,606,524 versus9,555,000 dense (+21.47%).
With separate partial/bias operations it is16,106,129 versus15,052,800 (+7.00%).
These work alternatives are not a latency or energy impossibility proof.
They explain why inverse arithmetic cannot be ignored when pricing MAC savings.

Queues use only predeclared input0 and sum18 layers over sequential physical
N128 panels. Product latency128 below is an illustrative contract, not a device
measurement. The dense service total is127,980 for every row in the table.

| Inverse lanes Q | Operation latency d | Buffers | Candidate service ticks | Reduction from dense |
|---:|---:|---:|---:|---:|
|1|1|2|145570|-13.744%|
|2|1|2|125517|1.925%|
|4|1|2|123316|3.644%|
|4|3|2|124072|3.054%|
|4|1|1|141814|-10.810%|

The constructive partial-state plus two-buffer inverse-register bound peaks at
about1.66MB per panel before pipeline/tag/control state, register ports and
routing. It is not a verified bank allocation or target memory-fit proof.
The checker validates dependencies, issue capacity, buffers, in-place barriers,
all inverse nodes, output density and schedule digests. The432 matched schedules
contain33,264 packets and713,472 inverse operations. Two complete persisted
witnesses are also replayable. Earlier explicit/folded controls on old modes
retain2160 schedules each; their all100 work and input0 queues are separate
from the new integer trajectory.

The two local numerical families each compare100,352 inverse output values:
old shared FP32 products with explicit sparse inverse, and grouped integer
products with explicit/folded inverse. Each pair is byte-identical with no zero
sign changes. These are one-source witnesses, not additional full-model or
packed-wire inference runs.

## Interpretation and remaining tests

Known normalization folding improves the resource requirements: on old modes,
Q2/two buffers changes from6.56% more service ticks to1.91% fewer. At Q4/latency1,
the removed halves were off this schedule's critical path, so its3.63% reduction
is unchanged. Removing operation counts does not automatically remove stalls.

The current receiver is a usable numerical test implementation and a bounded
schedule reference. Its practical energy benefit is unresolved, especially
against continuous dense6, PE-local partial retention and cheap low-precision
feedback. Source transform/statistic acquisition, code emission/decode, registers,
ports, final writes and weight residency all require pricing. GPU or CPU elapsed
time cannot substitute for those target costs. A second network's task result
alone would not settle this cost gate.

The native-source mask ceiling below tests admission-order headroom before
building another controller. Its exhaustive search is an offline diagnostic,
not the proposed runtime algorithm, and its own cost cannot be claimed free.

The related [TREWA](https://link.springer.com/chapter/10.1007/978-3-032-31654-7_39)
already uses live wavelet token reduction, and
[DPACS](https://hub.hku.hk/handle/10722/324825) already co-designs dynamic pruning
and sparse hardware dataflow. Their mechanisms and constraints differ; generic
wavelet pruning or generic hardware co-design is not sufficient novelty.


## Native mask ceiling follow-up

The [new bounded capsule](statistics/2026-12-04-spatial-mask-ceiling/README.md)
preserves an exhaustive screen of all32768 protected-LL masks on each of49
existing native B4 blocks, K768. Only row omission spends the same t4 directed
integer source-error budget; retained rows stay fine8. This isolates pruning
headroom and does not establish a packed-byte or task-quality advantage.

| Admission | Retained rows | Folded inverse vector adds |
|---|---:|---:|
| Original fixed drop order |695|1758|
| Ascending row error-cost order |638|1590|
| Exhaustive row/add work ceiling |638|1562|

Sorting current row omission costs reaches the minimum retained count, removing
57 additional rows (8.20% of originally retained rows). Across hypothetical
inverse-add/matrix-issue work weights0,1/4,1/2,1,2,4,8 the exhaustive choices
have the same totals638/1562. The extra inverse dependency optimization saves
only28 adds beyond simple ordering (1.79% of oracle inverse work). These weights
are sensitivity probes, not measured energy coefficients.

The simple order is a stronger next control than another elaborate mask solver
on this source. Its ordering work still needs charging, and remaining fine8 rows
can require more source bytes than the current0/4/6/8 representation. Next test
an optional bounded local drop order while retaining the old narrowing stage,
then compare full-network quality, source bytes and the same resource schedule.
No extra receiver product is needed to choose the order. The screen does not
establish generality, hardware efficiency or novelty of sorting/pruning.
