# Bounded admission order: source savings, controller cost and task tradeoffs

## Finding

Ordering current row-omission costs improves the earlier spatial precision
receiver without another matrix multiplication. On100 development inputs,
exact ordering removes10.57% of whole-model mathematical matrix/convolution
MACs, versus8.49% with fixed order, and reduces concrete source bytes by16.63%
relative to continuous direct POT6. A cheaper leading-bit rank removes10.50%
and reduces bytes by14.41%. All three have80 correct answers on this set.

The disjoint200-input check prevents an accuracy-dominance claim: exact and
leading-bit policies have168 and169 correct answers, versus174 for POT6 and173
native. Fixed order has168. These subset counts do not prove population
inferiority or noninferiority; they show the measured quality/cost tradeoff.
Neither policy is an established whole-device energy optimization or a selected
novel method merely because it combines pruning and quantization.

Complete evidence is in the
[development capsule](statistics/2026-12-04-spatial-order-development/README.md)
and [disjoint check/comparison capsule](statistics/2026-12-04-spatial-order-holdout/README.md).
The [earlier integer reference](2026-12-04-spatial-integer-resources.md) retains
its explicit/folded controls and native mask ceiling.

## Algorithm and controls

The existing Haar B4 source observer gives an integer upper squared error for
omitting each coefficient row, in the same current-tile unit as its fine8 norm.
The protected LL stays8. Fixed priority, exact ascending error, or coarse
ascending integer bit length determines the order of whole-row admissions.
A row is removed only if its actual upper cost fits the remaining integer
budget. The coarse key changes ranking, not the admission inequality.

After pruning, the old fixed priority and4/6/8 narrowing procedure remain
unchanged. This isolates the omission-order change. No labels, receiver outputs,
calibration, trained thresholds, additional decision GEMM or altered W8 weights.
The tolerance is the same globalt4 for all layers/inputs: upper squared source
error <= lower fine8 squared norm /16. This concerns the normalized fine8 source
representation; it does not certify task quality or include all original-source
quantization and network propagation errors.

Both sorted controls use a known stable odd-even16 network with63 comparators
and depth10. Exact keys are64 bits, coarse keys7 bits including the protected-LL
sentinel, with4-bit original-row tags. Coarse ranking additionally computes16
integer bit lengths per tile. The initial80-comparator bitonic implementation
was replaced before measured campaigns. Neither this generated sorter nor its
node count is claimed optimal. See [Batcher](https://www.cs.kent.edu/~batcher/sort.pdf)
and the historical small-network comparison in
[Valsalam and Miikkulainen](https://www.jmlr.org/papers/v14/valsalam13a.html).

Actual products use the declared K256 INT8/INT32 oracle, W8 scale multiply,
activation POT rescale, ordered FP32 partial addition and normalization-folded
inverse before bias. Real spatial edges use direct8. All18 MLP output
projections change; other graph operations retain native FP32 behavior.

## Matched model results

ConvNeXtV2 Tiny uses the pinned checkpoint, cached Imagenette2-160 validation
images transformed to224px and the original1000-class head. Development is ten
images/class at offset30; the subsequent check is20/class at offset50. Input
hash intersection is zero between these two sets, which are not claimed unseen
by all previous research. Cases/layers/t4 were specified before the second
check; no new model/data download or training. Relative L2 compares logits to
native logits. Source MB is decimal10^6B.

| Inputs | Policy | Correct | Native agreement | Logit relative L2 | Whole MACs removed | Concrete source MB |
|---:|---|---:|---:|---:|---:|---:|
|100|Native|79|100|0.00000|0.000%|—|
|100|Direct POT6|80|97|0.12691|0.000%|651.590|
|100|Fixed order|80|94|0.22252|8.489%|614.698|
|100|Exact order|80|97|0.21326|10.570%|543.237|
|100|Leading-bit order|80|96|0.21903|10.500%|557.721|
|200|Native|173|200|0.00000|0.000%|—|
|200|Direct POT6|174|193|0.12369|0.000%|1303.181|
|200|Fixed order|168|186|0.23583|8.424%|1232.350|
|200|Exact order|168|186|0.21730|10.550%|1088.179|
|200|Leading-bit order|169|186|0.21776|10.489%|1116.718|

The derived CSV/report contains exact values, input identities and paired
comparisons. On200 inputs, exact order loses10 correct answers and gains4
relative to POT6; leading-bit loses9 and gains4. A net correct-count difference
alone hides these paired changes. The original source-relative tolerance is
therefore insufficient to claim matched final quality.

## Concrete source bytes and retained pipeline costs

On development100, cached header/directory reads equal stored packet bytes;
uncached K-major header walks are552.587MB exact and567.072MB coarse. These
include real edges, strip alignment, mode headers, directories and POT exponents.
No per-row64B padding or unpriced continuous-code baseline penalty is added.
All100 mode/geometry ledgers are independently checked. Actual wire roundtrips
on the existing native28x28x768 source preserve602112 coefficient values per
policy numerically; nonzero FP32 bits are unchanged, signed-zero changes are
reported. This is not a packed full-model inference run.

Every policy prepares81900 spatial packets and213900 K strips over100 inputs.
Headers cost5.242MB, directories0.403MB and direct8 edges103.450MB. Exact order
reduces the coefficient strips to434.142MB. Source-code compression does not
remove earlier raw writes automatically, nor establish encoder, decoder or
receiver bandwidth. In particular, global-statistic dependencies and source
layout/retention still matter.

The source observer still computes2,628,403,200 integer-square values and the
Haar source transform1,889,280,000 scalar add/subtract operations. Ordering adds
5,159,700 scalar compare/exchange evaluations per100 inputs. Exact/coarse
key-plus-tag inventories are350,859,600/56,756,700 bits; this is a description
of compared/routed words, not gates, bit transitions or energy. Coarse ranking
adds1,310,400 bit-length evaluations. Source work is counted once per prepared
tensor, not repeated per N panel. Pipeline registers, control ports, latency,
actual swapping activity and implementation costs remain unmeasured.

## Receiver work and constructive queues

All100 inputs supply work counts. Dense matrix vector issues are7,526,400;
fixed/exact/coarse retain6,098,548/5,750,022/5,767,224. Folded inverse N128-vector
adds are3,479,376/3,143,780/3,170,552. Final outputs and dense-index partial state
remain dense; no RHS programming-count saving is inferred. The safe complete-
block read barrier and inverse buffers from the earlier study are retained.

For exact order, shared fused partial/bias ALU work plus inverse still exceeds
the dense inventory; separate partial/bias operations are close to dense.
Counting fewer matrix issues does not price all arithmetic, movement or state.
The source encoder/controller service is outside the following queue control.

Queue totals use only development input0,18 layers over sequential physical
N128 panels. Product latency128, partial latency2 and inverse latency1 are
counterfactual service contracts, not actual target cycles. Two inverse buffers
are assumed; the dense total is127980 service ticks.

| Inverse lanes | Fixed ticks | Exact ticks | Leading-bit ticks |
|---:|---:|---:|---:|
|1|145570|142231|142808|
|2|125517|123266|123605|
|4|123316|121661|121778|

At four lanes the conditional reductions are3.644%,4.938%,4.846%. One lane
still loses. These are not whole-network speedups or predicted chip timings.
Each policy's24-contract sweep has432 resource-checked schedules; all traces,
source identities and two persisted witnesses per policy remain in the capsule.
Dedicated inverse arithmetic, register ports/routing, banking, source service
and PPA must be justified before a hardware-energy claim.

## Prior work, validation and next gate

Energy-ranked live activation pruning already appears in
[DASNet](https://arxiv.org/html/1909.06964v1), including cumulative squared-energy
criteria, ranking-cost discussion and quantized deployment. Its prepared rates
and finetuning differ from this controller, but generic ranking-plus-quantization
is not new. WCC/STaMP/TREWA and the existing inverse/folding priors also remain
comparators; neither training-free deployment nor a particular array alone
establishes novelty.

All57 affected tests pass, including the zero-one exhaustive network test,
integer numerical/inverse/edge controls and corrupt admission traces.
Independent model auditors check19800 calls and737100 source-budget/admission
tiles across six model campaigns. Wire audits check5400 mode/geometry records;
1296 constructive schedules are independently resource-checked. The comparison
driver verifies matched input/weight/geometry identities, array hashes, paired
outcomes and concrete source-byte ledgers. Archive checks verify committed
blobs/logs, separately from scientific validity.

This produces a stronger bounded runtime control and a reusable evidence path.
Further work must address quality constraints and the source/inverse costs,
rather than infer energy from code bytes, CPU time or isolated MAC reduction.
A joint row/precision policy or a shape/data-dependent representation choice
needs its own matched numerical and physical-cost controls. All negative cases
here remain available for those comparisons.
