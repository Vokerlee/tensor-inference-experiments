# Source-fit correction has small output gains and a strong raw-baseline failure

The previous scalar-bound screen admitted no extra low-precision rows. Direct
complete-output measurement now shows small improvements from a past source
key, but also a stronger failure: on SANA at4bits, ordinary uncorrected RNE
has lower aggregate output error than every tested corrected policy. A source
energy reduction is therefore insufficient both for certifying and for ranking
these receiving-output errors.

This experiment measures the SAME source-only selectors and fixed encodings.
It does not tune keys or coefficients against observed receiving outputs.
The correction has exact cache values and a rational epilogue, so it remains
an optimistic diagnostic rather than a native FP32 implementation. No final
network-quality or energy gain is established.

## Population and correction

Reuse all8complete-output groups from ConvNeXt V2 and SANA,352source rows and
the original4/6/8-bit G256 POT grids:1056row/bit cases. BF16 inputs and the
fixed prepared W8 receivers remain unchanged. Output width is192 or1152,
not an N128 panel substituted for the whole layer. Valid K tails remain;
M16 is not padded to128. The four pinned parameter intervals are fetched only
on the standard bounded hosted runner, under the existing32MiB selection cap,
and checked against the previous raw-byte receipts. No local parameter read,
whole-model download, new capture, neural call, eigensolve or random draw occurs.

Let W be the n-by-k receiving matrix, x the source, q its fixed rounded value
and e=q-x. A source-only affine fit minimizes `||e-a*q-b*1||²`, where1 is the
k-dimensional vector of ones. Its ideal corrected output is
`(1-a)*Wq-b*W1`. With a selected earlier code vector qj, the three-direction
fit additionally subtracts `c*Wqj`. Current-key-only rescaling and raw Wq are
explicit strong controls. Current/previous products are uncorrected ordinary
products under the same W and bit precision, not free high-precision labels.

Latest and best-SOURCE-key policies at captured-order lags1,8,128 are exactly
those of the parent source screen. The best selector exhaustively searches
eligible source fits; it is unpaid here. It never uses the reference receiving
output. No eligible key falls back to the affine fit. ConvNeXt rows are
subsampled; lags describe captured order, not actual systolic availability.

## Exact receiving-output measurement

X and W have declared common dyadic units. Their integer forms are checked
against the original source and receiver identities. Before multiplication,
the absolute-dot bound `k*max_abs_source*max_abs_weight < 2^62` is verified.
Integer products therefore cannot wrap in the specified int64 accumulations.
Reference XW, each QW and the constant-direction product are retained as
integer arrays with their units. These receiving products are OFFLINE
counterfactual diagnostics; no extra receiving GEMM is proposed as an observer.

For rational a,b,c the producer forms each corrected error numerator using a
common coefficient denominator and sums its exact squared entries. The
independent auditor reconstructs the source bytes and pinned receiver, uses
integer einsum rather than matmul to verify every product, solves source fits
by generic rational Gram elimination rather than the centered formula, and
recomputes errors as output-Gram quadratic forms rather than corrected vectors.
It imports neither this producer nor its correction core. All source-selected
coefficients, keys, row norms, error sums and budget counts are checked.

Exact arithmetic removes diagnostic roundoff, not hardware costs or rounding
errors. Actual cached values need their backend-defect allowances. A finite
FP32 epilogue, coefficient representation, source/output retention, port
traffic, selection, warmup and completion readiness remain unimplemented.

## Results

Ratios below divide aggregate complete-output SSE by the SAME family's affine
control at that precision; smaller is better. Ratios are descriptive rounded
readouts of retained exact rational totals, not population risk estimates.

| Family | Bits | Raw RNE | Current key | Affine | Latest1 | Best source key1 |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt V2 |4|1.123883|1.128428|1|0.989329|0.957685|
| ConvNeXt V2 |6|1.024770|1.005703|1|0.996826|0.985248|
| ConvNeXt V2 |8|1.003812|1.001103|1|0.999362|0.990497|
| SANA |4|0.889902|1.000494|1|0.977513|0.963464|
| SANA |6|0.993078|0.999955|1|0.994588|0.991216|
| SANA |8|1.002092|1.001748|1|1.001440|0.998559|

All lag8 and lag128 readouts remain in the full report. Lag128 has no available
keys here and equals the affine control. Improvements and harms coexist at
individual rows: for example, case0/A4 best-source-key1 improves105rows and
harms22 relative to affine, with one warmup tie. Latest1 improves73 and harms54.
Thus source-residual improvement on every eligible row did not imply receiving
output improvement on every row.

The SANA/A4 raw control is also stronger than latest8 and best8. At SANA/A6,
raw RNE beats latest1 while best-source-key1 provides only a small improvement
over raw. At SANA/A8, latest1 harms the affine aggregate. The ConvNeXt best-key
gain is larger than its latest-key gain, but exhaustive key selection, cache
availability and arithmetic are still unpaid. No best-key advantage can be
credited as a cheap causal hardware result.

This preserves two distinct lessons. A failed sufficient bound does not imply
that correction cannot reduce actual output error. Conversely, source fitting
can rank actual output quality incorrectly, including making raw quantization
worse even under ideal correction arithmetic. Neither lesson is itself a new
general theorem; the hand receiver-harm regression makes the latter explicit.

## Decision and nearest controls

Do not promote this fixed source-fit dictionary to a main practical algorithm
or start a network campaign from these small ideal gains. It fails a strong
raw baseline in an important low-bit regime, has row-level harms, and has not
paid the selector or established native key readiness. A future alternative
needs a changed observation/error contract or a useful state mechanism, with
raw/current/affine controls retained. Another lag/model/threshold sweep is not
that change.

Generic online product reuse and its hardware realization already have prior
art. Calibrated low-rank activation-residual compensation is another established
comparison. This experiment reproduces none of those complete methods and
claims no superiority to them. It does establish the behavior and limits of
the explicitly implemented calibration-free source-only policy on these saved
receivers. Network suffixes, task metrics and photonic/systolic energy are
outside the measured scope.

## Execution and preserved serialization failure

[Successful run48952920613](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48952920613),
source `61f5a2eb08aa824071f9810059919203db0b6520`, passed six tests and
independent replay of9504exact output SSEs and646272integer product scalars.
All1056row/bit cases and every prespecified policy/readout are retained.

[First run48952745828](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48952745828)
passed five tests and completed all eight producer cases, then failed while
formatting a family rational sum exceeding Python's4300decimal-digit limit.
Its independent auditor was skipped. The atomic fix stores aggregate numerators
and denominators in hexadecimal, preserving exact values without disabling
the decimal limit, and adds a large-rational serialization regression.
All case values and all eight product files are byte-identical across attempts.
Both capsules and exact reconstructible logs remain in the
[complete evidence](statistics/2026-12-12-useful-product-output/README.md).
Hosted CPU duration is not target-chip performance or energy.
