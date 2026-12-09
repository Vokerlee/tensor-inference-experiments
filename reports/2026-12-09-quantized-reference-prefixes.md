# Quantized-reference prefix checks: correct pilot, unpaid savings do not survive

A simulator-side prototype checks quantizer codes and scale metadata using a
fast candidate, exact entry queries and finite-sign residual projections. The
constructed pilot reproduces the specified reference outputs, but the complete
implementation is slower than uniform reference execution in the recorded host
runs. Projection work greatly exceeds the reference arithmetic it removes.
This is a retained negative implementation result, not an acceleration claim.

## Compared observation contracts

The reference computes each matrix output by sequential FP32 multiplication and
addition in increasing K order. Inputs are bounded dyadic FP32 values that are
also exactly representable in BF16. The fast candidate uses ordinary NumPy
FP32 matrix multiplication. Codes are signed INT4/INT8, with one current POT
scale per output row and nearest-even rounding. Both codes and scales must
match; identical codes with different metadata are insufficient.

The prototype compares two paths. A source-bound control assumes valid
arithmetic error bounds for both candidate and reference. The projected path
instead estimates the actual algebraic residual of an arbitrary grid-admitted
candidate and adds a separate reference-arithmetic allowance. Neither path is
a certificate for unspecified matrix-core arithmetic.

The projected path fixes each row's refinement order before drawing signs:
candidate maximum first, followed by quantizer-margin order. It computes a
small set of products with fresh sign vectors, then updates them as entries
are recomputed. A finite-family union bound covers every possible stopping
prefix; unrestricted feedback-selected supports require a different argument.
The prototype uses exact bounded INT64 projection arithmetic and outward
reference bounds. POT exponents use binary threshold comparisons, avoiding
logarithmic boundary ambiguity.

The observation target is the complete code/scale tuple at this operator
boundary. Reusing the result in a graph requires matching every state value
that escapes the validated region. A raw-value fanout or unverified controller
history cannot be silently discarded.

## Pilot and paid cost

Three constructed shapes are M32/M128/M512, K128 and N128. No model, weights,
activation capture or neural-network trajectory was loaded. Both precisions
and both methods give 12 records. All codes and scales match the declared
reference in the recorded executions. Initial, strengthened-contract and clean
public-source versions reproduce every numeric array and non-timing statistic.

| Shape / precision | Source-bound exact entries | Projected exact entries | Additional INT64 projection MACs |
|---|---:|---:|---:|
| M32 / INT4 | 128 | 128 | 786,432 |
| M128 / INT4 | 512 | 512 | 1,671,168 |
| M512 / INT4 | 2,048 | 2,048 | 5,308,416 |
| M32 / INT8 | 176 | 136 | 786,432 |
| M128 / INT8 | 664 | 548 | 1,671,168 |
| M512 / INT8 | 2,672 | 2,176 | 5,308,416 |

Each avoided reference entry removes K128 scalar product/accumulate steps.
For INT8 the extra projection-MAC count exceeds saved reference-MAC counts by
153.6, 112.6 and 83.6 times. These are crossover ratios in a deliberately
limited linear-per-MAC cost model, excluding scheduling/setup differences.
They are not general timing lower bounds: integer projection and reference
operations can have different costs. Complete one-shot Python/NumPy CPU runs
are slower than uniform reference execution. These unrotated measurements do
not establish stable performance ratios, and say nothing about NPU latency or
energy. INT4 has no reference-query saving over the source-bound control.

The random pilot happens to contain no candidate quantizer mismatches. It
therefore provides no estimate of real mismatch frequency. Separate adverse
tests below exercise actual changed codes/scales and fallback.

## Correctness boundaries and adverse checks

The exact products `2^30,32,-2^30,32` sum algebraically to 64, while the declared
sequential FP32 reference gives 32. A candidate equal to the algebraic product
passes every exact algebraic residual check. An independent 127-valued output
anchor nevertheless exposes 28 changed codes in the four-row/eight-column
fixture; removing the anchor gives four changed scale exponents even when
code words coincide. Both prototype methods correctly recompute all outputs.
The finite-reference allowance is therefore essential.

Exact enumeration checks 625 four-dimensional residuals against all sign
vectors, with inclusion–exclusion counts for one/two/four/eight repeated probes.
An arbitrary-support attack has exact probability 0.3911 of finding opposite
coordinate sign patterns at N128/14 probes, versus an inapplicable 0.00787
prefix-family bound. The attacker chooses its support after seeing signs;
this does not contradict the predetermined-family guarantee. These are finite
mathematical checks, not natural-network failure rates.

Seven new public tests cover POT threshold neighbours, finite sign counting,
partial reference queries, cancellation/code/scale mismatches, zero inputs and
contract rejection. The independent archive audit reconstructs target outputs
and quantization using integer ratios, verifies every recorded reference value,
and checks realized projection bounds. It does not replace a general proof.

## Prior work and retained evidence

[Gaussian Freivalds](https://arxiv.org/abs/1705.10449v1) already verifies algebraic
products through projections and treats floating-point comparison thresholds.
[FP-Sketch](https://arxiv.org/html/2609.19758v1) already uses cached projections,
live noise thresholds and conditional entry recomputation for fault recovery.
[Murray v7](https://arxiv.org/html/2603.13334v7) separates finite-execution
deviation from real sensitivity under explicit activation/arithmetic assumptions.
The present code/metadata contract and fixed-prefix protocol are specific
comparison questions, not established novelty from those differences alone.

[Complete statistics and replay](statistics/2026-12-09-quantized-reference-prefixes/README.md)
retain every version's complete receipt/array, the finite counterexamples,
cost analysis and the original serialization failure. Canonical execution
source is `7448550da86a62f34cea6876337b661b379991fc`. This implementation is
retained for reproducibility; another threshold/model sweep is not justified
by its observed reference-query reduction alone.
