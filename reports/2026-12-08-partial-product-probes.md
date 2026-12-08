# Sampled low-bit error: opportunity and an unreliable selector

A six-bit source with a mean-remainder correction has substantially more local
headroom than the tested four-bit form. A cheap sampled controller does not yet
identify that headroom reliably. Preserve both facts; neither proves task
quality, energy savings or a new algorithm.

## Arithmetic and the information boundary

Reuse three saved packing-eligible decoder operators, ten complex orbits each
and sixteen saved spatial regions. There are 480 distinct source rows, shared
across both component products and all output-channel panels. Their 5,440
consumer-row observations are **not** 5,440 independent source-cache entries.

For an original signed A8 code row `q`, use the established decomposition
`q = d*h + l`, where `d=16` for A4 or `d=4` for A6, and `0 <= l < d`.
Approximate its receiving product by `d*h*W + mean(l)*sum_K(W)`. The omitted
term is `(l - mean(l))*W`. Weight-column sums are prepared from the same fixed
W8 codes; source scales and prepared weight scales remain unchanged.

This is known bit decomposition plus mean-residual correction. It is related to
Precision Gating and earlier shared residual-moment controls; it is not a new
identity. The error metric is the relative L2 distance from the **encoded A8
receiving products**, pooled across all consumers of one source. It precedes
inverse transforms and subsequent layers.

A proposed full-A8 probe row could expose low-bit partial sums in a decomposed
integer PE while retaining its normal A8 output. That would need additional
accumulators, reductions, control and routing. It is a proposed datapath change;
the current FP8 interface does not supply it. Launching a separate receiving
matrix product to obtain the score is excluded from the runtime design.
All complete products in these scripts are offline diagnostics.

## Perfect-selection controls and realistic packet costs

The perfect selector sees every actual receiving error, solely to measure
opportunity. It is unavailable to the runtime controller. A stronger optimistic
format keeps a separately pooled one-bit mode per row and a two-byte integer
low-bit sum for selected rows. The latter recovers the exact mathematical mean
using known K64/K256. Bodies have 32-byte alignment; common scale metadata is
excluded from both sides. Sidecar addresses, ports and physical transfers remain
unpriced.

| Local relative-L2 budget | A4 rows admitted by perfect selector | A6 rows admitted by perfect selector |
|---|---:|---:|
| 5% | 1 / 480 | 449 / 480 |

At that budget, A4 saves just 66 of 61,440 source bytes under this optimistic
format. A6 saves 7,618 bytes (12.40%), before correction and control costs.
The A6 point requires 10,616 padded 128-lane correction operations. An uncached
coefficient-delivery count is 2,717,696 bytes; residency could reduce those reads
but needs explicitly retained coefficients and sufficient ports. This is not a
measured miss count or a comparison using interchangeable byte-energy prices.

Inline per-row mode headers are a weaker format: alignment can increase size
even for RAW fallback. Both inline and pooled calculations are preserved;
the negative conclusion does not depend on choosing that weaker layout.

## What the actual sampled policies do

Compare fixed leading 4, 8 or 16 columns of every consumer. A maximum of
per-consumer sampled ratios is conservative but still not a bound on unsampled
columns. Pooling sampled error and reference energy across consumers avoids
rejecting the whole source because one individual denominator is tiny. Neither
score observes the full current error.

Probe every fourth or eighth source row and retain its A8 output. Decisions
for intervening rows use only the last probe; the stream starts in A8. State
resets for each source family. Same-row probes of every row are also retained
as an information diagnostic: they require all A8 inputs and cannot realize
the projected low-bit input-bandwidth saving.

At a 5% local budget, the pooled A6 policies give:

| Sample columns / cadence | A6 source rows selected | Selected rows exceeding budget | Optimistic source bytes saved |
|---|---:|---:|---:|
| 4 / every fourth row | 318 | 13 | 4,680 |
| 4 / every eighth row | 392 | 20 | 6,324 |
| 16 / every fourth row | 306 | 12 | 3,936 |
| 16 / every eighth row | 357 | 12 | 4,154 |

Even an every-row pooled 16-column observation wrongly accepts eight of its
438 selected rows. Merely increasing sample width or frequency does not make
this controller safe. Thresholds, all failed cases, the maximum-score controls
and sixteen random four-column A4 controls are retained in the complete data.
Random or weight-norm-selected columns require routing or prepared permutations;
those are separate costs, not free physical probes.

## Decision and next comparison

Do not promote this sampled policy to a full-model implementation. Its local
violations, correction work and unknown circuit costs need a different guard or
policy. The six-bit perfect-selection point remains useful as a bounded
opportunity result. Neither the negative A4 point nor the sampled-policy failure
rejects all dynamic quantization.

A future candidate must beat fixed A6/A8 controls at matched complete-network
quality, charge correction/state/metadata traffic and provide a causal decision
without an extra receiving GEMM. Any same-row reference, learned per-network
threshold or free partial-product monitor must be declared explicitly.

[Complete statistics and verification](statistics/2026-12-08-partial-product-probes/README.md)
retain all five campaigns, source versions and verbatim prototypes. Integer
splitting checks cover every signed symmetric A8 code; the independently rerun
A6 maximum-score controls match all 480 source rows. Peak memory is below
2.18 GB with no soft/hard/OOM events in these five runs. No new model, capture
or output tensor archive is created. Earlier complete-decoder runs with soft
memory-pressure events remain separately reported.

## Stronger static cost admission

Before adding more controller machinery, exclude A6 where packet alignment
prevents a source-capacity saving. K64's six-bit body still occupies 64 bytes;
its sum metadata and correction would add work without shrinking that body.
Keep those families in A8, with no new modes or probes. K256 saves 64 body bytes,
minus its two-byte low-bit sum. Only 160 of the 480 rows are statically eligible.

This simple stronger control changes the 5% local-budget results:

| Policy | A6 rows selected | Selected rows exceeding budget | Optimistic source bytes saved | Correction vector operations |
|---|---:|---:|---:|---:|
| Perfect current selector | 134 | 0 | 8,288 | 536 |
| Pooled 4 columns / every fourth row | 84 | 9 | 5,188 | 336 |
| Pooled 4 columns / every eighth row | 112 | 15 | 6,924 | 448 |
| Pooled 16 columns / every fourth row | 72 | 8 | 4,444 | 288 |
| Pooled 16 columns / every eighth row | 77 | 7 | 4,754 | 308 |

The perfect selector's 13.49% source saving is a stronger opportunity result
with far less correction work than the unrestricted format. However, the
sampled causal policies still exceed their local budgets; static cost admission
does not repair their missing information. Coefficient residency, sidecar ports,
physical transfer granularity and task quality remain separate requirements.

[Complete admission statistics](statistics/2026-12-08-sixbit-cost-admission/README.md)
preserve every policy, source and resource record. No receiving products or
models are reloaded for this calculation.

## Sampling-order scope

The original captures use evenly spaced tile indices. Their serialized
sixteen-row episodes do not establish raster-neighbor traffic or deployment
probe failure rates. The [exact-code delta follow-up](2026-12-08-exact-code-deltas.md)
retains these indices and separately tests true neighboring direct windows
inside saved patches, under a different encoded-operator contract.
