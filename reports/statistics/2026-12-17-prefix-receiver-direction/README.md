# What a useful wide prefix can tell us about a narrow tail

This replay separates three reasons a narrow continuation can fail admission
at a normalized receiver. The actual result can miss its tolerance, available
measurements can agree with both good and bad results, or the measurements
can be sufficient while their certificate arrives after the wide issue
reservation.

The frozen inputs come from the [joint-tail audit](../2026-12-17-reused-prefix-joint).
They comprise 48 archived ConvNeXt V2 panel inputs and six archived Wan
temporal pairs, the latter evaluated with implicit im2col and temporal
Winograd. Four candidate formats and four wide-prefix orders or lengths
give 240 input/format pairs and 960 prefix cases. The two Wan paths lower the same temporal contrast of a 3D convolution.
Implicit im2col packs raw tap values. Temporal Winograd transforms four
input frames along the time axis and folds the difference of the spatial
outputs into its inverse. Each mode uses its own native prefix schedule.
The normalization diagnostic consumes the temporal difference.
The measured error is the absolute RMS of the difference from the normalized
wide reference. The diagnostic applies RMSNorm to that temporal difference
as one input. It measures a different quantity from taking the difference of
two separately normalized frames.

## Resolving output direction

With useful wide prefix \(a\), decoded tail map \(W\), raw tail \(x\), and
coding residual \(e=q-x\), compare the visible directions of
\(R=(a+Wx,\sqrt{\varepsilon})\) and \(Q=(a+W(x+e),\sqrt{\varepsilon})\).
A positive proof factor \(\gamma\) on the augmented candidate leaves its
direction unchanged. For absolute RMS \(1/d\), the sufficient test is

\[
 \frac{4d^4}{4d^2-1}\|\gamma Q-R\|^2 - \|R\|^2 \le 0.
\]

For each positive factor in the fixed menu, the same source Gram and anchor
band energies drive a small static coefficient table. Neither the source-side
gain heuristic nor the best of 11 factors adds an admission to the matched
unscaled tables across the tested observation heads. An exact common proof
factor can also be too restrictive. Two compatible radial output pairs can
each satisfy the tolerance and have disjoint intervals of feasible positive
proof factors. The archive verifies these examples using synthesized source
vectors and the same fixed (W), anchor and source Gram.

The fixed-map search separately constructs a failing normalized output from
the same anchor and Gram, by rotating the unknown source directions. Its
witnesses use arbitrary real orientations compatible with the linear map and
observations. The finite-input search below changes native BF16 coordinates
and keeps the entire narrow code and quantizer header fixed. The two kinds
of witness have distinct domains.

| E4M3FN path and natural prefix | Absolute RMS limit | Observed passes | Observed passes with a failing ambient alternative | Certified with 4 paired tail projections | Certified with 16 | Certified with 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt GEMM, 1 of 3 blocks | 1/32 | 48/48 | 48 | 46 | 48 | 48 |
| ConvNeXt GEMM, 1 of 3 blocks | 1/64 | 48/48 | 48 | 6 | 36 | 48 |
| Wan implicit im2col, 27 of 36 blocks | 1/16 | 1/6 | 1 | 0 | 0 | 0 |
| Wan temporal Winograd, 20 of 27 blocks | 1/16 | 6/6 | 6 | 0 | 0 | 0 |

For Winograd at \(1/16\), each of the six passing cases satisfies the
unscaled criterion with exact outputs as well. Each has an ambient failing
alternative and a separate radial pair with disjoint common-factor intervals.
Two failing alternatives remain with 64 paired tail observations. The
result distinguishes the coverage of the candidate computation from the
coverage of the information available to its controller.

## Same native codes and different decisions

A four-coordinate reflection preserves the exact joint Gram when its normal
is orthogonal to the decoded codes. In the convolution path it changes a
single transformed plane, then reconstructs the raw frames. The search
checks each coordinate's native BF16 representability, the original code and
header by re-encoding, the range extrema and the unchanged wide prefix.
The final witness is applied to the original input and verified independently
of its individual proposals. Every retained alternative preserves the
observations being tested.

Of 422,983 proposals over the longest natural prefix in each input/format
pair, 19,451 were valid and 9,233 accepted by the increasing-error search.
Sixteen final examples change a threshold decision: nine INT4 GEMM,
one E2M1 GEMM, four implicit im2col and two temporal Winograd. On Wan
call 63 with INT8, implicit im2col changes from 2.612% to 4.149% and
temporal Winograd from 2.857% to 3.346%. Both cross 1/32. The two edits
are separate witnesses for their respective observers. This search establishes
existence for those fixtures. The counts measure the search's coverage and
do not bound the full set of possible native alternatives.

## Paying for the extra observation

A paired projection measures both (x) and (e) on one right singular
direction. With \(r\) directions and \(K_t\) tail terms the extra dense
observation costs \(2rK_t\) scalar products per row. The three source Gram
moments and projections of the prefix anchor are separate costs. Four paired
observations cost 4,096 products in the ConvNeXt example. Sixty-four paired
observations cost 229,376 products in the Winograd example, the nominal
multiplication count of one \(1792\times128\) dense tail.

The resident-operand dispatcher protects the original wide issue reservation.
At the ConvNeXt E4M3FN limit of 1/32, with eight contexts, one slot per
matrix issue, 2,048 observation products per slot and four scalar guard slots,
the four-projection guard certifies 46 rows from their values and arrives
in time to dispatch 30 narrow continuations. The 16-projection guard
certifies 48 and dispatches 12. The modeled completion times are 228 and
264 slots, with 301,248 and 362,016 observation products, against 288 slots
and 104,640 observation products for the four-anchor-projection baseline
without tail probes. The model charges only work issued before the deadline.
With four slots per matrix issue, the two guards dispatch 46 and 48.
Therefore more information improves the numerical decision and can reduce
the number of times the fast issue path can act on it.

The simulation uses the archived decoded map and resident operands and
charges projections, matrix issue reservations and scalar guard slots.
A hardware comparison of full convolution keeps the two source-bank
paths, transform initiation, prepared-weight residency, result storage
and inverse placement explicit. Those stages are measured separately in
the [banked convolution replay](../2026-12-17-ltx-banked-lowering-schedule)
and the [shared-source circular-buffer replay](../2026-12-16-conv-circular-feeder).
These are diagnostic errors and modeled schedules. Chip time, energy and
generated-video quality remain open.

## Comparing the two complete hardware paths

Use equal raw source arrivals, learned filters and consumer outputs. Both
implicit im2col and Winograd can execute on the matrix unit. Compare
bank reads, retained input, prepared-weight traffic and storage, array
issues, transform arithmetic and the result store at their own boundaries.

For dense spatial \(F(2,3)\), one 2×2 tile and one N128 panel, a simple
mapping uses \(4\lceil9C/K\rceil\) implicit im2col issues and
\(16\lceil C/K\rceil\) Winograd issues, with \(C\) input channels and
\(K\) terms per array issue. This assumes one output position or one
transform plane per issue and cross-tap packing for implicit im2col.
With 64 input channels and K128 the counts are 20 and 16. With K256 they
are 12 and 16. Issue width can reverse the order for the same convolution.

A K-width issue sends up to 256 B to the matrix unit. A completed N128
FP32 vector takes 512 B on the result path. If the inverse is external
and all 16 planes cross that path, it sends 6,144 B more than four direct
spatial vectors on the same link. A local inverse exports four vectors
and retains its intermediate traffic and operations locally. In the
external case Winograd must avoid more than 24 full array issues just to
reduce the sum of those two movement terms. This calculation assumes each
plane is accumulated over all its fragments before return and treats both
interfaces' payload as bytes. The two links can have different rates and
different energy per byte.

The [LTX banked replay](../2026-12-17-ltx-banked-lowering-schedule)
gives an example under matched operands and receiver tolerance. Both
routes satisfy a relative RMS budget of 1/128 after RMSNorm on call 1.
With 16 KiB of result storage, the modeled last spatial output arrives at
40,124 ticks for implicit im2col and 124,953 for Winograd. With 2 MiB,
the times become 39,424 and 32,264. In the larger store Winograd saves
15,360 issues and reads 22,364,160 more prepared weight bytes. At equal
quality, more or fewer modeled ticks and joules depend on different
resource costs.

The [matrix-rate replay](../2026-12-16-conv-matrix-rate) holds preparation,
link service and buffers fixed while changing only the matrix issue
duration. Its narrow Winograd path wins all eight tested comparisons at
five modeled ticks per issue and loses them at four. It uses fewer
matrix issues in both cases. This explains why a faster matrix multiplier
can remove a Winograd advantage. A combined comparison should report
completed spatial vectors per common clock tick and error after the same
consumer, with source bank mapping, transform rates and inverse placement
declared. The [stencil replay](../2026-12-17-ltx-stencil-receiver) shows
why that last detail matters: at the RMSNorm cut im2col gives lower pooled
error in all 105 regions, yet a diagnostic spatial stencil can reverse
the ordering in 83 of them. A bank layout or transform must fit both the
service budget and the numerical budget of the relevant graph.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50086393404)
checks 491 geometry controls, joins the 240 previous input/format rows and
replays 7,776 dispatch profiles. The [index](index.json) binds the source
and input objects and the six run logs. Two preliminary finite-search runs
stopped at equality of a list and a tuple containing the same coordinates.
The final comparison canonicalizes the coordinate representation. Earlier
passing versions match the shared certificate scores and threshold decisions
within binary64 tolerance. The approximate orientation search can reach
different feasible directions, each checked against the same constraints.
From the repository root at the frozen source, with the workflow's pinned
NumPy and SciPy, run
`OPENBLAS_NUM_THREADS=1 python scripts/audit_prefix_receiver_direction.py --output results/prefix-receiver-direction`.
