# Sparse residual signs and early resolution of a numerical test

The replay keeps the [same encoded activations and receiving
maps](../2026-12-17-bucket-receiver) for INT8, INT4, E4M3FN and
E2M1 with power-of-two packet scaling. It covers the fixed W8
GEMM, Wan temporal contrasts and paired SANA fragments for both
implicit im2col and Winograd. The source cells use the visible
packet peak and declared representable values. Floating cells
honor signed zero. This is exact decoded arithmetic with the
fixed receiver matrix, including the diagnostic linear readouts.

## What sparse flags reveal

Fixed column geometry selects 4, 12 or 24 lanes to observe.
The same positions are offered in four forms: the visible code
cell alone, one sign bit, a sign bit plus a half-cell bit,
or the exact residual. Exact residuals take more information
than the two-bit option. The rest of the input retains the
original source energy and 24 group splits. The source encoder
has the residual before an array issue. The numerical interval
score treats the selected lanes as singleton groups, bounds
their uncertain squared-energy contribution by exact
water filling, and evaluates a precompiled upper for the
receiving norm. The replay always offers the pooled certificate
as well. It is not a hardware implementation of the arithmetic.

With E2M1 at 1/16, the 24 two-bit offers separate all the saved
opposite-accuracy examples from the prior address, group and lane
energy searches. An adversarial search under those same sparse
bits finds a new failing input on 23 of the 25 passing original
GEMM rows. It preserves encoded signed zeros, scale, source
endpoints, signed sums, energy, the existing grouped energy
split and the now-revealed intervals. The search working inside
group/bucket intersections preserves additional local moments.
Neither 24 signs, 24 sign-and-band pairs, nor even 24 exact
residual values gives an E2M1 certificate for a passing GEMM
row at that tolerance.

There are localized gains. For SANA Winograd INT8 at its
horizontal difference and 1/32, 12 sign-and-band pairs certify
20 of 48, compared with 14 from the pooled test and 17 when
only using the visible code cells at those positions. The
actual pass count is 42. For the SANA Winograd local output
at 1/64, 24 exact residual values certify 21, compared with 11
pooled, with 38 actual passes. These are diagnostic fragments
and do not establish native occupancy or performance.

## Determine the late test before a full array result

A sufficient squared-error cap U and relative tolerance 1/k
make the late test depend on whether the candidate squared
norm is at least (k+1)^2 U. A sound lower bound on that norm
can prove the pass ahead of time. A sound upper bound below
the threshold proves this test must fail. The latter can skip
a futile tentative issue and go wide even when the real narrow
result would have met tolerance.

The before-issue scenario uses sums and energy of the encoded
source to bound the candidate norm without another full
contraction. The prefix comparison uses the exactly observed
partial result and measures the residual receiving capacity of the
remaining columns with their own signed sums. The decision thresholds
remain rigorous on the modeled arithmetic. Prefix observations on
the composed convolution readouts are diagnostic because a physical
schedule may expose plane values at a different boundary. The
GEMM control has three K256 issues with a separate six-K128 wide
path. No partial narrow computation is reused on wide retry.

The following totals use the 24 two-bit observer on the same
48 GEMM inputs. The staged option screens before the first
issue and again after one or two narrow issues when the row
remains undecided. An early pass still completes all narrow
issues, and an early failure completes the wide path. These
totals count matrix issues only, before metadata acquisition,
partial return, interval checks and retained-source service.

| Narrow format and tolerance | Always wide | Test after full narrow | Screen before issue | Screen before issue and at prefixes |
| --- | ---: | ---: | ---: | ---: |
| INT8, 1/64 | 288 | 402 | 390 | 337 |
| E4M3FN, 1/64 | 288 | 432 | 420 | 359 |
| E2M1, 1/16 | 288 | 432 | 288 | 288 |
| E4M3FN, 1/32 | 288 | 174 | 174 | 174 |

For E4M3FN at 1/64, four rows can skip before the first issue,
19 further rows can stop after one issue, 23 after two, and
two run through the late test. All 48 actual narrow outputs
meet tolerance in this fixture, but the stated certificate
does not admit any. At tolerance 1/32 it admits 43, and twelve
knowing two prefixes can resolve the pass without waiting for
the last issue. Those twelve still need their complete narrow
output. The reduced issue counts in the failed-admission
regimes leave the tested schemes above the wide baseline
before observer charges. The table does not estimate runtime
or energy.

## Reproduction

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50041789299)
stopped when a proposed witness did not preserve the newly
reported interval. The fixed search intersects candidate cells
with that interval before accepting a move. The
[corrected run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50041936008),
[before-issue run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50042054770),
and [prefix run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50042553719)
agree on the overlapping arithmetic, admissions and saved
witnesses. The last run checks 7,950 controls across 199
captured geometries and 3,024 layout rows. The
[archive index](index.json) binds all four runs and 104
source and data objects.
