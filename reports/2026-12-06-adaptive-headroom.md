# Pre-transform headroom: a weak compact selector and a sparse activation lead

Reducing integer headroom before F2 reduces matrix work on the existing SANA
DC-AE captures, at a source-error cost that varies substantially between layers.
The first compact certified selector is too conservative to explain a large
benefit. A separate opportunity is more attractive: a sparse HIGH activation
part can sometimes replace a full extra array vector with one short vector
correction, without changing the selected quantized operator. That correction
is counted here but has not yet been executed or scheduled on the target.

## Compared source paths

The same 48 operators comprise 24 decoder convolutions on each of two captured
inputs, with 16 frozen 6x6 regions per operator. No model or weights were loaded.
There are 4,864 unfolded source windows/K256 groups. These sampled windows do
not determine full-image digit rates or changed-network quality.

Each source pixel/128-channel cell uses the existing symmetric INT8 producer
quantizer with a containing power-of-two scale. Before the integer F2 transform,
headroom h ranges from zero to six. A window/K256 common exponent is the larger
of its minimum live source exponent and its maximum live exponent minus h.
Alignment uses exact left shifts and nearest-even right shifts. F2 coefficients
are then normalized by exact common-power removal and split into two INT8 parts.
No post-transform activation requantizer is introduced.

The h6 path matches every historical normalized code/exponent identity. The
single-window Q8 control quantizes original BF16 values directly on one scale
per window/K256, avoiding the producer path's double rounding. It is an essential
static control, not a proposed new algorithm. Original BF16 storage remains
available for other consumers.

## A compact current-block certificate

The proposed 16-bit source header contains a signed nine-bit scale exponent,
five-bit code-energy logarithm/zero sentinel and two-bit quantization-error
bucket. Every finite BF16 single-value cell is tested: source-scale exponents
range from -139 to 122, including subnormals. This assumes gradual underflow;
flush-to-zero arithmetic and downstream FP32 overflow require separate guards.

The error tap derives an upward-rounded Q0.8 residual magnitude from BF16 bits,
then sums its integer squares. Bucket levels are zero, C/8, 3C/16 and C/4 scaled
by the squared source step, with C=128. The current reference conservatively
includes padded lanes; geometry-aware live-lane bounds remain a stronger control.
Code-energy and residual taps each require an 8-bit square/reduction path.
Their hardware area, rate and energy are not established by this prototype.

Directed Q32 bounds combine lower source-code energy, upper initial quantization
error and upper additional alignment error. Integer square-root rounding makes
the decision conservative. Exponent gaps of at least 64 bits use sticky-zero
handling; no arbitrary-width denominator is needed. The smallest certified h is
selected for one global relative source-window tolerance. If none passes, the
policy explicitly requires original-BF16 fallback. The condition controls source
norm error, not relative convolution output or whole-network quality.

Controls include a wider exact code-energy/residual tap and an exponent/zero-only
header. The wider logical fields need at least 52 bits, or seven packed bytes;
that packing is not implemented. It must not be priced as the compact two-byte
format. Observed-error selection is saved as an offline ceiling, not a runtime
controller or a guarantee on unseen inputs.

## Fixed modes and actual output-panel geometry

Relative L2 below pools unfolded source squared errors and source energy within
each captured input. Matrix vectors include actual N128 panel multiplicity.
Historical preparation records prove every W8 panel nonempty; projection exactly
reproduces all historical h6 issued-vector totals without loading weights.

| Source path | Source relative L2, input 0 / 1 | Matrix vectors, input 0 / 1 |
|---|---:|---:|
| h6 | 0.015963 / 0.016272 | 172771 / 177542 |
| h2 | 0.015965 / 0.016275 | 161755 / 167029 |
| h1 | 0.016017 / 0.016337 | 144209 / 147189 |
| h0 | 0.017016 / 0.017469 | 118952 / 119043 |

These are not operator-output errors. For example, input 0's early
`up_blocks.4.0.conv` has h0 source error 0.0486 versus h6 0.0244. Pooled averages
hide such sensitivity. The single-window Q8 control has source errors
0.016606/0.017003 and unweighted source-vector counts 35591/35639, slightly
better than h0's 35592/35640. Neither fixed h0 nor producer-before-expansion
quantization is a novelty claim.

## Adaptive decisions are currently modest

At a global 4% source-window tolerance, the compact header certifies
2071/2432 and 2132/2432 windows. Eligible-only matrix counts are 137846/145422,
against 140982/150039 for h6 on those identical windows: reductions of only
2.22%/3.08%. The remaining 361/300 BF16 fallbacks are excluded from both sides;
there is no full-execution saving estimate. At 2%, coverage falls to 78/87
windows with no matrix-vector reduction; at 1% and 0.5%, none pass.

At 4%, the wider tap certifies every window and uses 152010/153375 matrix
vectors, versus h6 172771/177542. Its larger metadata and observer cost remain
additional. The exponent-only bound certifies no windows at any tested tolerance.
Preserve these weak controls rather than treating a conservative bound as useful
solely because it is valid.

## Sparse HIGH activations are a different opportunity

For unchanged h6, some transformed source rows have only one or two nonzero
HIGH digits. A route could retain the LOW array dot and form the HIGH dot from
cached W8 rows using scalar-times-vector operations. It then uses the existing
paired scale/retirement order. No extra matrix product is needed to choose this
route; presence/count can be collected while generating the necessary digits.

| Maximum HIGH degree | Removed h6 matrix vectors, input 0 / 1 | Padded N128 vector correction steps, input 0 / 1 | Added W8 row-read bytes, input 0 / 1 |
|---|---:|---:|---:|
| 1 | 13633 / 12097 | 13633 / 12097 | 1745024 / 1548416 |
| 2 | 23732 / 21915 | 33831 / 31733 | 4330368 / 4061824 |

Every degree-one correction in these samples has a HIGH coefficient of magnitude
at most two, allowing sign/shift/add operations. The degree-two maximum is five.
These are measured coefficient ranges, not bounds on future data. Unrestricted
coefficients require a guarded general route.

One removed array vector omits a 256-byte LHS transfer and 512-byte result.
Each padded W8 correction row instead reads 128 bytes and performs 128 scalar
products/additions. These are different data-path edges and cannot simply be
subtracted as energy. Index/count packets, partial registers, local reads,
conversion, VPU issue capacity and bank contention remain additional. The old
[sparse HIGH-weight ELL result](2026-12-05-sparse-high-winograd.md) concerns sparse
weight columns with gather/padding obligations; it is not this activation-row
route.

The strongest next numerical gate is unchanged-h6 sparse correction with cached
weights and bit-identical group/final retirement checks. Then compare h0/h1/h2
operator errors against the existing post-transform Q8, reciprocal frontend and
BF16 controls. Final-network intervention and a physical memory/issue schedule
are still required. Sparse routing could be useful even if compact precision
selection remains weak.

## Prior work and evidence

Live activation scales in
[Chikin and Kryzhanovskiy](https://openaccess.thecvf.com/content/CVPR2022/html/Chikin_Channel_Balancing_for_Accurate_Quantization_of_Winograd_Convolutions_CVPR_2022_paper.html),
mixed-precision outlier paths in
[LLM.int8](https://arxiv.org/abs/2208.07339v2), and prepared sparse Winograd in
[WINS](https://openaccess.thecvf.com/content/ICCV2025/papers/Park_WINS_Winograd_Structured_Pruning_for_Fast_Winograd_Convolution_ICCV_2025_paper.pdf)
are established comparators. A combined optimization needs a useful, affordable
runtime mechanism and full numerical/resource comparisons; combining familiar
labels or counting absent MACs does not establish a new method.

Public probe source `668b5991` completes in 6.99 CPU seconds at 653548 KiB RSS.
Independent audit source `ed55acf4` verifies 139,460,608 transformed padded values,
58,368 choices and every saved integer bound in 14.09 seconds at 102140 KiB RSS.
The first audit's one-ULP masked-reduction discrepancy is preserved with its log;
the corrected audit retains the report's reduction shape. Current UINT64
rescaling source `986cfefd` is separately checked against a rational oracle.
All 19 affected tests pass. CPU duration is not target runtime.

The [complete evidence capsule](statistics/2026-12-06-adaptive-headroom/README.md)
contains all per-window statistics, weak cases, successful/failed logs and
checksums. There is no measured target energy saving, executed sparse correction
kernel, changed-network quality result or confirmed novelty claim in this screen.
