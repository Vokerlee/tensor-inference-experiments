# Representation capacity interacts with weights, output state and recomputation

The three-way comparison now has1,712 conditional profiles and6,804 independently
audited new frontier points. It reuses5,367 old raw BF16 controls rather than
rerunning their arithmetic. Smaller local source storage can change which weights
remain resident or how often source data is loaded. It gives no universal energy
advantage, especially once additional digit products are charged.

## Matched interfaces and scope

All paths use2MiB argument and2MiB result arenas, K256/N128 INT8 matrix primitives
and the verified six-plane receiver. Both128KiB im2col placements are retained.
The BF16 source exists in general memory; common upstream neural computation is
outside this feeder comparison. Its full-network storage/release is not changed.

The raw path retains a source cohort or K stripe and either caches four transform
coordinates or recomputes current rows. The new local producer path converts
BF16 into symmetric pixel128 codes at every ingress, with a256B recoding buffer.
It charges encoding values/groups, source headers, common-grid scans, INT16
transform work, exact normalization/splitting, masks, exponent lifetime and the
extra paired-result register. No general-memory source-format saving is borrowed.
Compact and padded128 source layouts remain explicit alternatives for small C.

A producer row can contain one or two INT8 parts. Dense one-part and two-part
controls preserve separate matrix input/output and MAC counts. Actual full-image
part rates are unknown; the old sampled masks are not extrapolated. Both controls
reserve the safe receiver state. Global quality is not inferred from them.

Transformed-code controls prepare raw post-A8 values once, then either stage them
in an available subset of general memory or retain them wholly in arguments.
Preparation uses window,4/8/16/32-window caps or matched-cohort subtiles. Source
halo reads follow those actual nested partitions. Cached weights have identical
addresses in both phases; an argument-only tensor cache also survives both phases.
Preparation may therefore limit weight retention even when consumption fits.
Available4/64MiB stage budgets exclude other live graph data; neither proves a
complete64MiB network placement. Argument-only caches avoid general stage traffic.
The current column-copy implementation remains charged and is not the final
strongest direct-fill control.

These are declared serialized schedules with one physical N128 output panel's
receiver state. Multiple logical output panels could trade result capacity for
more reuse. That standard blocked control remains open; none of these frontiers
is claimed optimal over every legal loop order or physical bank mapping.

## Evidence that changes the next choice

For512px C256->256, the minimum-general-byte raw witness uses4,992 context
activations and32 weight fetches, transferring140.77MiB across the listed general
source/weight edges. The local producer uses3,200 activations and32 fetches,
with138.17MiB. Thus its advantage at this comparison point is mostly56MiB less
array-code programming, not eliminating raw weight reloads that an appropriate
raw cohort already avoids. A minimum-programming raw point instead fetches
weights1,562 times; using only that point would overstate the case for recoding.

At512px C512->256, minimum-programming witnesses both activate6,400 contexts.
The producer retains the full coded source and transfers426.15MiB on listed
general edges. The raw witness uses K stripes and transfers647.78MiB. Producer
weight fetches actually rise from3,124 to4,784; fewer source rereads outweigh that
increase in the byte sum. This is a joint source/weight tradeoff, not a pure
weight-compression result.

On1024px C128->128 and C256->128, the best raw stream already reaches399 cohorts,
6,384 activations and16 weight fetches. The producer reaches the same values and
the same general-edge byte totals. Source capacity is therefore not a sufficient
reason to recode those shapes. Possible frontend arithmetic differences and
additional digit work still need pricing. A geometry-only capacity gate can
exclude an unsupported capacity-saving argument without deciding total energy.

The following illustrative witnesses first minimize context activations, then
general bytes, using padded weights and im2col outside arguments. The last column
allows the declared available64MiB general stage or an argument-only cache.
It is not a table of energy optima.

| H x W, C -> O | Contexts: raw / producer / transformed | General MiB: raw | General MiB: producer | General MiB: transformed |
|---|---:|---:|---:|---:|
|32 x32,32 ->1024|128 /128 /128|4.12|4.12|4.12|
|64 x64,1024 ->1024|1024 /1024 /1024|90.88|86.82|186.05|
|128 x128,1024 ->512|1792 /1792 /1792|182.40|166.41|409.76|
|256 x256,512 ->512|3200 /3200 /3200|323.03|156.93|792.93|
|512 x512,512 ->256|6400 /6400 /6400|647.78|426.15|1923.62|
|512 x512,256 ->256|3200 /3200 /3200|186.73|138.17|928.18|
|1024 x1024,256 ->128|6384 /6384 /6384|551.21|551.21|2669.59|
|1024 x1024,128 ->128|6384 /6384 /6384|275.86|275.86|340.44|

Transformed-code results depend strongly on the selection objective. On512px
C256->256, minimizing its general bytes instead uses16,640 context activations
and151.94MiB. All alternatives remain saved; an apparent staging disadvantage
under one selector is not a proof that no transformed-cache schedule can win.
Direct filling and output-panel blocking can further change the result.

## Port traffic prevents a source-byte-only conclusion

On512px C512->256, one dense part uses3,072MiB across the matrix input/output
interfaces; two parts use6,144MiB. On512px C256->256 the corresponding totals are
1,536/3,072MiB. These counts do not disappear when the multiplier itself is faster.
Scalar typed transforms, encoder work, local access reuse and cache writes are
separate costs, rather than a percentage inferred from port totals.

For a fixed pair of witnesses, let delta_G be raw general bytes minus producer
general bytes, delta_P the corresponding programmed-code difference, and S the
producer's additional port bytes when moving from one part to two. Let q in[0,1]
parameterize that additional part rate. A deliberately partial three-edge slice
favors the producer when

`q*S < (e_G/e_IO)*delta_G + (e_P/e_IO)*delta_P`.

Here e_G is a common price per listed general-memory byte, e_P per programmed
weight-code byte and e_IO per matrix-interface byte. This slice omits arithmetic,
other storage/control actions and physical transaction sizes. It is not a
necessary or sufficient total-energy condition. The summary records exact signed
coefficients and rational two-edge slices instead of inventing energy prices.

## Quantizer and physical-access controls remain mandatory

Prototype per-value division counts do not establish that hardware must execute
a scalar FP32 division for every code. The already measured raw reciprocal
control changes426/476 codes on the two old captures; pooled local L2 remains
0.01839027/0.01736640 versus division0.01839032/0.01736642. These are legacy-order
sampled operator results, not exact code identity or new full-network validation.
A practical reciprocal/multiply or integer encoder requires its own costs and
rounding contract before claiming an integer frontend beats raw quantization.
The earlier BF16-intermediate transform controls also remain relevant.

Logical source-value uses are not physical SRAM reads. Register/line-buffer reuse,
packing, bank conflicts and ports can change the realized cost. The action set
also does not separately price operand-code-buffer reads, including the explicit
prepared-column copy into a retained transform cache; step-buffer reads are
listed separately. For the declared non-bypassed graphs those code reads must
be added before any total-energy calculation. Direct filling can remove a copy,
while a physical bypass can remove a buffer operation; neither follows from the
current aggregate counters alone. Specialized
Winograd grouping also has hardware precedent: the [documented NVDLA atom](https://nvdla.org/hw/v1/ias/unit_description.html#winograd-convolution) and
inverse reduction are not an ordinary giant GEMM. Moving a reduction or converter
must account for the partial state and feedback traffic it creates.

## Verification and next experiments

The [complete evidence](statistics/2026-12-06-representation-costs/README.md)
retains all inventories, exact source/header/phase audits, physical weight-cache
fingerprints and96 selected comparisons. Clean public8344781b generated counts;
a3c4c4c0 independently checked every new point;1104e472 summarized them. Tests
cover source/header lifetime replay, nested halos, persistent state, tail layouts,
part envelopes, rejected missing costs and exact coefficient arithmetic.
No models or weights were loaded for these runs.

Next add multi-output-panel result blocking and direct transform-cache filling
as strong controls. Then test bounded reuse of already prepared operand rows:
observe packets during the first required output-panel pass, retain those fitting
a fixed cache and reuse them for later panels. Zero/one/two-part statistics may
support cheap admission. Numerical codes can remain unchanged; benefits, write/
metadata overhead and prior work must be checked before calling it a new method.
A bank/port trace model is more useful next than another model download. Complete
network interventions follow a candidate with a credible full-cost allowance.

The [raw multi-panel column control](2026-12-08-multi-panel-columns.md) now
counts that first blocking alternative on four recorded shapes. It reduces
repeated transform work but holds more output state and increases programming
in the selected comparisons. Producer/transformed-cache paths have not yet
received matched multi-panel planning, so this follow-up is not an updated
three-way energy ranking. Direct filling and finite combined service remain open.

The later [paid three-representation panel study](2026-12-08-panel-representations.md)
adds raw coordinate-row caches, producer caches with explicit copy/direct-fill
graphs and logical code-buffer reads for all three families. Existing materialized
controls already share preparation across all N panels and retain their original
stage/receiver contract. Physical combined service and energy remain open.

To regenerate at the named source versions with existing linked reports restored,
use fresh destinations and the recorded bounded resource settings:

```sh
.venv/bin/python scripts/probe_winograd_representation_costs.py --raw-schedules results/joint-raw-schedules-20261206/report.json --raw-audit results/joint-raw-audit-20261206/report.json --producer-stream results/producer-coordinate-stream-20261206/report.json --radix-proof results/radix-pair-retirement-20261206/report.json --stage-mib 4 64 --output results/representation-costs-20261206
.venv/bin/python scripts/audit_winograd_representation_costs.py --source results/representation-costs-20261206/report.json --output results/representation-audit-20261206
.venv/bin/python scripts/summarize_representation_costs.py --source results/representation-costs-20261206/report.json --audit results/representation-audit-20261206/report.json --output results/representation-summary-20261206
```
