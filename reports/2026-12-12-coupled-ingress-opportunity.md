# Known paired ingress improves independent SR but loses to nearest rounding

Receiver-signed adjacent-pair coupling reduces independent stochastic-rounding
expected output error by about 2–3.5% on the eight retained full receivers.
It nevertheless has **1.886–2.517 times the squared output error of unchanged
nearest rounding** in every family/precision aggregate. It beats nearest
rounding in none of the 1,056 source-row/bit-width cases. The prespecified gate
for a further hardware or task campaign therefore fails.

This changes the error law at ingress rather than observing it after GEMM.
It is a test of a known CoSR specialization, not a new rounding algorithm.
No native energy or whole-network task score is inferred from these local
expected-error results.

## Executed and independently replayed

[Run 48919362459](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48919362459)
passed five tests, the complete producer and independent four-outcome replay
at `176a510e7e1cc220cc32bc4565f1e2415d20e07c`. There were no failed attempts.
The auditor imports neither the new producer nor its moment implementation.
It checks all finite counts, integer Grams, correlation ceilings, offline
controls, per-row values and complete aggregates. Its reference products use
extended precision with 63 explicit fraction bits; the producer uses FP64.
Their comparison tolerance is numerical replay tolerance, not a native safety
allowance or a relaxed accuracy threshold.

The same source capsule and complete fixed-W8 output domains are retained:
two ConvNeXt groups with 128 rows, K=768 and N=192; six SANA groups with
16 rows, K=2880 and N=1152. This is eight saved groups in two families, not
the older 20 N128 panels, all three families or complete network inference.
The SANA logical K256 tail has 64 values. The BF16 source, fixed W8 baseline
and native A8 candidate identities match their unchanged parents.

## Known law and comparison target

[CoSR Appendix C.1–C.2](https://arxiv.org/html/2612.10972v1) already supplies
the pair covariance optimum with fixed scalar marginals. It also covers
preselected nonadjacent pairings and a larger shared-uniform XOR family.
Here one prepared sign of the full-output receiving-column inner product
chooses common or complementary thresholds for adjacent activation pairs.

Each source uses the existing covering power-of-two grid at 4, 6 or 8 bits.
P256 finite thresholds preserve their own discrete marginals; their bias
relative to the original BF16 values is included, not assumed zero. Pair
seeds are assumed independent. All moment values are evaluated analytically,
so no pseudorandom bank or Monte Carlo uncertainty is involved.

The reference is the exact-real linear operation on the same fixed W8 values.
The reported quantity is conditional expected squared output L2 error for SR,
compared with the deterministic squared error of nearest rounding at the same
bit width and scale. The full receiving bias product and RNE error products
are offline diagnostic oracles. Neither is proposed as a runtime observer.
This is not a tail guarantee or comparison to another weight precision.

## Full aggregate results

| Family | Bits | Independent SR / RNE | Coupled SR / RNE | Coupled SR / independent SR | Coupled wins over RNE, rows |
|---|---:|---:|---:|---:|---:|
| ConvNeXt | 4 | 2.1800 | 2.1171 | 0.9711 | 0/256 |
| ConvNeXt | 6 | 1.9501 | 1.8866 | 0.9674 | 0/256 |
| ConvNeXt | 8 | 1.9484 | 1.8862 | 0.9681 | 0/256 |
| SANA | 4 | 2.5730 | 2.5171 | 0.9783 | 0/96 |
| SANA | 6 | 2.2780 | 2.2096 | 0.9700 | 0/96 |
| SANA | 8 | 2.0183 | 1.9489 | 0.9656 | 0/96 |

Ratios use sums over the declared saved rows. They are not task-score ratios,
estimates of a neural input population or measured energy improvements.
The MSE guarantee against independent SR is fulfilled; that weaker baseline
would have hidden the failure against RNE. This says nothing against the
paper's separate training motivation of retaining sub-grid updates.

The receiver-only ceiling uses exact integer pair Grams and an upward Q256
bound on the largest normalized column correlation. Its bounds are 161/256
for the ConvNeXt receiver and 136/256, 58/256, 136/256 for the three SANA
receivers. Some individual column correlations are substantial; the small
realized aggregate gain must not be described as uniformly negligible
correlation. All ceiling descriptors and per-row error values are retained.

## Cost and scope of the rejection

A sign-only table is 16 bytes per K256 group if delivered for every source
row, plus four bytes for the SANA tail. The ideal pair construction uses
128 uniform threshold bytes instead of 256 per full group. Nearest rounding
uses none. Entropy generation, sign delivery/cache, reflection, comparisons,
fanout, buffers and ports remain paid; these symbolic counts are not measured
circuit energy. A4/A6 retain the proposed INT8 K256 execution geometry here;
no extra throughput from smaller codes is assumed. Native integer support
and the 128 FP32 output lanes remain explicit architecture constraints.

The successful producer used 3.59s elapsed / 212,264KiB peak RSS, the independent
audit 9.09s / 241,180KiB on the bounded standard hosted CPU runner. These are
reproducibility measurements, not target-chip performance. Four unchanged
pinned weight intervals totaling 20,496,384 payload bytes were fetched only
into that runner's transient cache. No model, source capture, local parameter
download or network inference was added.

Park this fixed adjacent-pair law as a sufficient replacement for RNE on these
receivers. CoSR already minimizes expected error within its fixed-pair class;
trying other within-pair joint tables cannot improve that optimum. Different
pairings, cross-pair dependence, changed marginals, larger blocks or a different
consumer objective remain outside this rejection. Larger XOR blocks are
already prior work and require their own paid label-selection analysis.

[Complete evidence](statistics/2026-12-12-coupled-ingress-opportunity/) retains
all finite counts, exponents, integer pair Grams, per-row error/ceiling controls,
report, independent audit and the exact reconstructible log. Capsule:
1,866,653 bytes, SHA-256
`6988af6524c80457c99f8dc2c5d55338ac7ffd95fb8ed82e608fffcaedaaf5c0`.
Report SHA-256:
`a1704e6ab81d06c2f628419356f86f1d583c2da7aa8c71c4ef887dc451b902c6`.
