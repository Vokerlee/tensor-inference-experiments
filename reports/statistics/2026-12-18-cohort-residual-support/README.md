# Shared sparse corrections and reuse of prepared weights

The study tests a correction that can add new output directions
after a four-bit activation encoding. The producer selects some
input coordinates and packs their coding residuals into INT8
K256 fragments. A new weighted product adds the correction to
the four-bit result. The reference uses the same fixed learned
map with the original activations. The receiving RMSNorm is a
diagnostic continuation.

The cohort contains two rows with the same weights. The replay
uses three captured Wan pairs for each of implicit im2col and
temporal Winograd, and 24 pairs from a captured K768/N128 GEMM.
Each pair uses an INT4 or E2M1 base, with uncorrected INT8 or
E4M3FN as its corresponding wider control. The maps use the
same normalization conventions as the [packet gain comparison](../2026-12-18-ray-aligned-source).

## What is shared across rows

The per-coordinate score uses the squared coding residual,
the squared length of that weight column and the row's source
energy. This score is available before matrix evaluation.
Summing the scores across rows gives a common mask. A second
common policy varies the prices of the two rows to minimize
the worse remaining score. Weighted top-support selection gives
a lower bound on that discrete objective for each price, while
every realized mask gives an upper bound. Independent masks
are the control with separate weight layouts.

The resident-block control restricts the common repair to
whole original K256 packets and runs one correction for each
selected packet. It uses the original weight layout. The
traffic assumption is that both products execute before the
corresponding weight block is evicted. The control charges an
INT8 residual, per-fragment scale and a packet bitmask. The
physical packing model counts one extra issue per selected
K256 fragment, row, and output panel for every repair policy.

The upper–lower bracket of the balanced compact mask is within
0.101% of the upper value in the tested Wan cases and 0.603%
in the GEMM cases with nonzero remaining score. That measures
the optimization gap for the source surrogate. It does not
give the gap for the error after the receiver. For example,
at 4,096 terms the balanced compact E2M1 Winograd mask passes
1/16 on zero of three pairs. Separate masks pass on all three.
At 256 terms, the separate E2M1 masks intersect in a median of
28 allocated terms for im2col and 30 for Winograd.

## Where a payload saving is possible

A 256-coordinate compact correction with 256 outputs stores
65,536 B of prepared weights at one byte per weight, plus
512 B of coordinate indices. Let (P) be the padded baseline
reduction width and (H) the padded correction width. Under
equal byte prices and one prepared repair transfer shared by
the entire cohort, its smallest break-even cohort must satisfy

[
Bigl(P/2-H-2H/256igr)>HNw+2m.
]

Here (w) is the bytes per weight and (m) the number of selected
coordinates. The original weights and scale fields have common
cost in this comparison. Compared with the 8-bit source, Wan
with one correction fragment requires at least 16 rows for
im2col and 21 for Winograd, assuming one-byte packed weights.
With two-byte weights the thresholds are 31 and 42. A two-row
pair is below all four thresholds. The calculation does not
charge an additional source read or the work of gathering and
packing the RHS.

No tested Wan repair passes 1/32 on both rows. At 1/16 the
compact Winograd repairs that pass use 4,096 selected terms,
already exceeding the source byte allowance of the wider
baseline. The original-weight block variant has no joint pass
at 1/8 for any tested Wan pair. These are replay counts for
the evaluated layouts and objective, not lower bounds over
all sparse residual choices.

The captured GEMM gives a smaller viable region of the
accuracy and source-payload tradeoff. For an E2M1 base with
one resident correction block, 21 of 24 pairs pass 1/16,
compared with 8 for the uncorrected base and 24 for E4M3FN.
At 1/32 the same counts are 3, 0 and 24. Excluding common
base scale fields, the repaired path uses (384+256+2+1=643)
source bytes per row versus 768 for E4M3FN, a saving of 125 B
if the original RHS stays resident. It issues four matrix
fragments while the wider control issues three. Under a serial
byte and issue service approximation, even with no extra
weight transfer, a latency gain requires the time to transfer
125 bytes to exceed the extra issue and selector costs. The
spectral source bound certifies zero of these one-block pairs.

## Reproducibility

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50216281833)
evaluates 77 directed controls, 60 pair/format cases, 300 correction
budgets, and 1,200 repair layout cases. The
[first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50216071495)
reproduces the overlapping observations and predates the
resident-block control. The [archive](index.json) binds 188 frozen
source and input objects and the two logs. Weight sizes and reuse
are architectural accounting assumptions. The audit evaluates
no device implementation or task-level quality.
