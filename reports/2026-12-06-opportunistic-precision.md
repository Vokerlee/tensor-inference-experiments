# Opportunistic A9 improves frozen operators at baseline A8 matrix work

A current-row degree rule approaches the pooled output error of full A9 while
retaining one LOW INT8 matrix vector per row. All48 frozen operators improve
over their original-source A8 controls. This is a useful numerical candidate,
not an established energy improvement or a complete-network quality result.
Exact result caching subsequently gives little reuse; caching individual weight
rows is a stronger traffic control, with vector arithmetic still required.

## Runtime algorithm and numerical contract

The original BF16-exact captured patches undergo the established FP32 F2 input
transform. Each plane/row/K256 group has its own live source scale. Prepared
W8 codes and scales are identical for all alternatives. Quantization uses the
historical symmetric A8 and A9 encoders, with code limits127 and255.

Write the A9 code as `q9 = low + 256*high`, where LOW fits signed INT8 and HIGH
is −1,0,+1. Count its nonzero HIGH entries, S. For a global threshold t in
1,2,4,8, select A9 only when `0 < S <= t`; otherwise select ordinary A8.
The selected row's own scale follows it. There are no fitted per-layer ranges,
offline activation centroids or additional receiving matrix products.
The global thresholds are screened algorithm variants; these two inputs are
not an unseen test set establishing a universal policy.

The array executes one LOW dot against the same W8 bank. Selected HIGH entries
gather the corresponding weight rows and add or subtract their128 components.
The generic executor sums the unshifted HIGH result in FP32, multiplies it by256
and merges it with LOW once. Ordered K-group accumulation, two scale factors,
the established inverse transform and bias complete the operator. Every group
agrees with an independent binary64 integer dot after its INT32/FP32 casts.

The reference computes both encodings and materializes arrays. A proposed
streaming implementation still needs a range pass and retained source until
the scale is known, fine encoding/counting, descriptors and coarse encoding of
rejected rows. A K256 FP32 source row alone occupies1024B; LOW storage is256B.
Those costs are not measured by the removed matrix-vector count.

## Measured operator outputs

Two existing SANA DC-AE captures supply24 convolution operators each. Each uses
the same16 sampled source windows, weights, output reference and FP32 retirement
as the earlier controls. Relative L2 below pools output squared errors and
reference energies across operators within one input; it is not image quality.
Matrix vectors and vector steps include actual padded N128 panel multiplicity.

| Policy | Relative L2, input0 / input1 | Matrix vectors per input | Additional vector steps, input0 / input1 |
|---|---:|---:|---:|
| Fixed A8 |0.01839032 /0.01736642|110912|0 /0|
| Fixed A9 |0.01405913 /0.01345000|221824|0 /0|
| Adaptive A9, t=1 |0.01833329 /0.01731791|110912|5158 /5415|
| Adaptive A9, t=2 |0.01830699 /0.01726449|110912|22698 /21693|
| Adaptive A9, t=4 |0.01825961 /0.01712741|110912|81294 /83366|
| Adaptive A9, t=8 |0.01416474 /0.01387586|110912|258338 /265343|

Every adaptive variant improves all24 individual operators in each capture.
For t=8, the largest layer error ratios to fixed A8 are0.91166/0.90174.
Pooled error is0.75%/3.17% above full A9, with half its matrix vectors but
2.33/2.39 correction steps per LOW vector on average. These are different kinds
of work and cannot be subtracted as equal-cost operations.

The saved source-only screen also retains A10, wider A14/32639 controls and an
exact radix16 split of A8. A9 has the largest useful sparse-HIGH coverage here;
A14/32639 have no HIGH rows with S<=8. The A8 radix16 case has no S<=2 rows and
only64/44 S<=8 rows per110912 panel-weighted vectors. This particular exact
nibble-exception route therefore lacks broad coverage on these samples; it
does not rule out approximate INT4 quantization or other networks.

## Exact-result reuse fails to remove much correction work

A signed HIGH pattern fixes an unscaled128-output sum under one fixed weight
bank, independently of the source scale. The cache admits only required miss
results; there are no speculative products. Every plane/K/N128/cohort starts
cold. The screen retains both conditional sample orders, cohorts16/64, FIFO/LRU,
thresholds4/8 and bypass/result/weight-row alternatives:112 cases per operator.
Neither sample order is a measured complete-image raster schedule.

The following t=8 example uses window-major order, cohort64 and LRU. Result
entries occupy512B plus16B of tags; weight-row entries occupy128B plus2B of tags.
Results compare approximately equal state capacities. Bytes are conditional
aligned padded K-major logical transfers, not physical bank energy.

| Cache | Per-context state | Correction steps saved, input0 /1 | RHS bank bytes read, input0 /1 | Extra local value reads+writes, input0 /1 |
|---|---:|---:|---:|---:|
| Bypass |0B|0 /0|33067264 /33963904|0 /0|
|4 result entries|2112B|9335 /8567|31872384 /32867328|30019584 /30738944|
|16 weight rows|2080B|0 /0|12057344 /12763520|33067264 /33963904|
|16 result entries|8448B|13674 /11526|31316992 /32488576|30019584 /30738944|
|64 weight rows|8320B|0 /0|7700864 /8150656|33067264 /33963904|

The8KiB result cache saves only5.29%/4.34% of vector steps while adding roughly
30MB of local transfers. Keep it as a weak variant. The comparable weight-row
cache removes76.71%/76.00% of RHS bank reads but retains all corrections and adds
local traffic. Tags, comparisons, writes, port service and replicated state
must be priced before declaring either cache worthwhile.

## Strong hardware alternatives and prior work

Sparse HIGH array passes may already gate zero multipliers. Coalescing LOW/HIGH
inside the output accumulator can avoid a second external FP32 result frame;
injecting sparse descriptors near the array can avoid a dense HIGH input bus.
Neither a fully active dense-MAC baseline nor an unavoidable second512B output
transfer is a fair universal assumption. Weight residency, partial forwarding,
clock activity, quantization and VPU scheduling still need a joint model.

Online tables and arithmetic reuse are established in
[T-MAC](https://arxiv.org/html/2407.00088v1) and
[LUT-GEMM](https://proceedings.iclr.cc/paper_files/paper/2024/file/a4f98ce85f440ee269b0df57b4368719-Paper-Conference.pdf).
[OASIS](https://arxiv.org/html/2507.23035v4) already combines prepared centroids
with live hardware outlier detection and parallel compensation.
These are required comparators, not evidence that the measured controller is
novel. Its particular preparation contract, useful operating region and full
resource/quality tradeoff remain the contribution to establish.

## Evidence and reproduction

The [immutable capsule](statistics/2026-12-06-opportunistic-precision/index.json)
preserves five full JSON reports and all96 numeric containers, plus commands and
logs, without checkpoints or captured operand copies. The
[attachment manifest](statistics/2026-12-06-opportunistic-precision/evidence.json)
binds packets, precision maps and per-region error data. Negative cases remain.

The independent numerical audit checks107,347,968 coverage code values,
212,336,640 FP32 group-output values and27,131,904 final values. It imports no
new coverage encoder, selector or sparse executor. Historical loaders,
quantizers, W8 preparation and inverse conventions are shared but checked
against immutable old identities. A second independent timestamp-based audit
replays all5,376 cache cases without importing the cache model or probe.

Reproduce the commands in the archived `opportunistic-evidence-20261206`
reproduction manifest after restoring the capsule and its existing parent
captures/checkpoint. The source programs are
`probe_post_precision_coverage.py`, `probe_opportunistic_precision.py`,
`audit_opportunistic_precision.py`, `probe_carry_pattern_cache.py` and
`audit_carry_pattern_cache.py`. Full changed-network validation and physical
energy/cycle estimates are subsequent gates, not results of this capsule.
