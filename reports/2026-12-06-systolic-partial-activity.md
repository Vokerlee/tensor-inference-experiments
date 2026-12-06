# Sparse HIGH removes little live arithmetic but substantial conditional forwarding

The [adaptive A9/S8 result](2026-12-06-opportunistic-precision.md) now has a
same-code hardware-activity comparison. Its HIGH array passes contain only
1.27%/1.30% of all nonzero products, so treating them as fully active dense
passes severely overstates arithmetic savings. In a declared partial-forwarding
chain, however, their sums still cross many register boundaries. This makes
forwarding a plausible optimization target while leaving actual energy open.

## Explicit architecture and observation scope

The conditional reference keeps W8 resident in a K256/N128 bank and forwards
I32 partial sums between stages. A physical stage handles one or two adjacent
logical K positions. K tails occupy the front or back of that fixed footprint.
This is not a claim that the target uses this topology. An output-stationary,
transparent-stage, reduction-tree or other array requires another model.

All48 existing frozen operators use identical A9/S8 source codes, row scales,
prepared weights and integer group results. They supply4,320 plane/K/N128
contexts and76 groups. A context is processed separately; no large traces are
saved. Every group result matches the earlier independently audited identity.
Front/back placement and stage grouping preserve the same integer output.

Twenty-four cases per operator combine two stage widths, two tail placements,
two conditional sampled-window orders and three schedules: LOW only with
external correction, interleaved LOW/HIGH, and batched LOW then HIGH. Issued
tokens omit zero source rows but retain physical K/N padding. Both array-part
schedules compute exactly the same selected source as LOW plus correction.

Internal word hops count nonzero I32 partials crossing stage boundaries. XOR
counts compare the **same register across successive tokens**, excluding the
output boundary. They do not compare neighboring stages. Zero-start and
zero-end transitions are retained separately; stall cycles, held contexts,
clock activity, glitches and physical capacitances are not modeled. A fixed
pipeline skew changes arrival time but not the assumed uninterrupted order.

## Fair same-precision control

| Obligation | Input0 | Input1 |
|---|---:|---:|
| LOW array vectors |110912|110912|
| Selected HIGH array vectors |58632|60037|
| Same-code two-part array vectors |169544|170949|
| Sparse padded weight-row/vector steps |258338|265343|
| LOW nonzero products |2538855409|2545467629|
| HIGH nonzero products |32603602|33488479|

The full-A9 control's221824 vectors has different source precision on rejected
rows. It remains a quality comparator, but169544/170949 is the direct execution
comparator for this exact selected source. HIGH passes have many zero products
that a strong array can already gate. The observer counts actual nonzero weight
products rather than assigning32768 active MACs to every HIGH vector.

## Forwarding and ordering still matter

For two logical K per stage, front-aligned tails and window-major sample order:

| Schedule | Nonzero internal word hops, input0 /1 | Adjacent internal XOR bits, input0 /1 |
|---|---:|---:|
| LOW only |1799017228 /1799490891|28305350927 /28421219609|
| Interleaved LOW/HIGH |2561518623 /2593242899|45201077092 /45622636008|
| Batched LOW/HIGH |2561518623 /2593242899|41211927680 /41740429084|

The HIGH contribution has23.39/23.70 nonzero forwarding hops per nonzero
product in this topology. Zero-multiply gating does not automatically remove
those transfers. Removing HIGH decreases the stated internal XOR count by
37.38%/37.70% against interleaving, or31.32%/31.91% against the stronger batched
order. These are activity counts, not percentages of energy saved. VPU weight
reads, correction arithmetic, input traffic and other array components are extra.
All alternate placements and sampled orders remain in the full report.

The general distinction between arithmetic and streaming is established in
[Peltekis et al.](https://arxiv.org/html/2304.12691v3). Their evaluated
output-stationary BF16 design is not this I32 partial-forwarding reference;
its reported power numbers cannot calibrate these counts.

## Coalesced outputs remove an easy but unfair traffic credit

Without coalescing, the two-part array exports86806528/87525888 bytes of FP32
values. Coalescing LOW/HIGH before that boundary reduces both to56786944 bytes,
equal to LOW-only array output traffic. Interleaving needs up to512B of retained
LOW state. Batched coalescing instead reaches32768B plus64B of row tags in these
contexts and uses reordered output identifiers. It cannot inherit a free single
register. Both add the128-component HIGH shift and LOW merge for each refined row.

These are array-boundary transfers. In the LOW-only reference this boundary
carries unmerged LOW, and final correction/retirement still follows. Common
final-result memory writes are not counted as saved. A correction unit moved
before the FP32 boundary changes that boundary's value sequence and requires
its own activity model; payload size alone stays512B per output row.

## The vector service floor is a separate constraint

Assume an ideal array accepts one vector per cycle and a correction unit handles
one128-component row step per cycle at the same frequency. Even with perfect
overlap, correction requires at least258338/265343 service slots versus the
same-code array's169544/170949 input slots: a1.524/1.552 ratio. Two parallel
row-step units reduce that correction-only floor to129169/132671 slots; four
make LOW array input service the larger of these two obligations.

These are conditional resource lower bounds, not actual target cycles or proof
that one implementation is slower. Finite cohorts, context programming, fill
and drain, output stalls and overlap must be scheduled. Gather/cache ports,
casts, merges, source quantization and finite queues can raise the lower bound.
Fewer RHS bank reads do not eliminate local row accesses or correction steps.

A bounded integer correction path is worth comparing with a general FP32 VPU:
for S<=8 and symmetric W8 magnitude<=127, an unshifted HIGH sum has magnitude
at most1016. That permits narrow internal arithmetic before an I32 merge, but
does not supply weight ports or throughput for free. General signed I8 weights
can reach+1024 and need a wider signed guard. Auxiliary correction before FP32
retirement is already present in
[M2XFP](https://chenzhangsjtu.github.io/files/2026-ASPLOS-M2XFP.pdf); the placement
or decomposition alone is not a new contribution.

## Evidence and limits

The [statistics capsule](statistics/2026-12-06-systolic-partial-activity/index.json)
preserves all1152 cases, group identities, source provenance and command/log
attachments. Seven focused tests cover signed integer dots, temporal versus
spatial transitions, tail placement, zero products with nonzero forwarding,
coalescing state and a miniature probe with an independent integer oracle.
Complete group outputs also match the earlier independent audit. This does
not independently validate a target RTL switching trace or physical energy.

Run the archived command with the existing parent captures/checkpoint and
`scripts/probe_systolic_partial_activity.py`; the helper is
`scripts/systolic_partial_activity.py`. Target dataflow, realizable correction
service and strong asymmetric activation quantization are the next gates.
