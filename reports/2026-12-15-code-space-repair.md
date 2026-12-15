# Exact code-space recovery and boundary-limited reference work

The first frozen hosted run passed all 32,768 small-domain sources, 36
128/256-coordinate sources, two recovery controls and five independent damage
tests. The lazy algorithm reproduces the complete reference code vector;
it accounts for earlier code changes without substituting trial residuals
for reference residuals.

The cost outcome is mixed. Boundary-sparse sources need substantially fewer
scheduled linear terms, while all-midpoint sources require more than direct
execution. The simpler support-mask control matches the interval algorithm's
linear-work ledger in 33 of 36 large cases. This is a fixed-point capability
result and a baseline comparison, not native FP32 conformance, network quality,
energy improvement or established novelty.

## Reference and available state

The reference processes coordinates in order: add feedback from earlier local
rounding errors, quantize to a fixed uniform grid with nearest-even ties, and
retain the new local residual. A cheap trial quantizes the original coordinates
independently. Prepared triangular algebra expresses the reference correction
as a base row query on trial errors plus columns driven by actual code changes.

The interval method uses a prepared absolute row sum and the current past trial
error maximum. Equal endpoint codes certify a coordinate; otherwise an exact
row is queried. Every changed code generates its future column update,
including changes accepted without a row query. The support-aware control
uses the small-norm boundary mask and queries those rows directly.

The source and trial codes remain available. Trial errors are reconstructed
when queried; a full trial-residual tensor is unnecessary in this implementation.
The correction vector, prepared bounds, coefficient/index service and source
lifetime remain paid. Only codes escape the declared region. Preserving an
escaping controller or residual state would require a stronger contract.

## Complete cases and independent checks

| Domain | Declared evidence |
|---|---|
| Small exhaustive | Eight 3-coordinate feedback operators, all 16³ five-bit source vectors each; p3 uniform rounding |
| Large fixed-point | K128/256, three fixed coefficient seeds, six frozen source patterns; BF16 source and p4 output grid |
| Recovery controls | A wrong trial-residual repair, and a certified changed code whose omitted update corrupts a later code |
| Damage controls | Changed output, source/operator binding, ledger, coefficient identity and missing certified update all rejected |

The producer uses exact Fractions. The independent auditor imports neither
candidate nor producer and evaluates the original recurrence using integer
arithmetic, checking rounding parity, fixed-point divisibility and widths.
It also checks the transformed direct recurrence, interval/mask traces,
prepared coefficients, declared row domains and ledgers. Both direct
references and both repair methods agree on every admitted case.

Small cases outside the mask norm premise remain in the corpus. The general
interval algorithm works there; the specialized mask API refuses them.
For the four nonzero small-norm operators, each 4,096-source domain contains
816 sources whose trial codes differ from the reference. Thus copying the
trial output is not a generally correct matched baseline. The zero operator
needs no corrections or queries.

## Representation and arithmetic

The large reference uses a three-group, depth-limited feedback matrix with
signed power-of-two coefficients. Its inverse expansion terminates after the
quadratic term. The corresponding receiver coefficients are exactly BF16
representable, and all stored output codes decode exactly in E4M3FN.

The exact common value quantum is 2⁻³¹. Observed aligned values need at most
33 signed bits; prealignment integer products need at most 47. All audited
operations fit the declared signed-int64 model. The hand-derived 34-bit value
bound does not mean that every raw intermediate multiplication fits 34 bits.
This is not a statement that a FP32 reduction produces the same result.

## Scheduled linear terms, including losing cases

Ranges below cover the three frozen coefficient seeds. A term denotes one
nonzero coefficient visit and its nominal product/add, including recorded
zero operands. This is an equal-term proxy, not a hardware cost.

| Source pattern | Direct T, K128 | Repair, K128 | Direct T, K256 | Repair, K256 |
|---|---:|---:|---:|---:|
| Balanced finite-binade indices | 1,891 | 168–209 | 7,395 | 827–872 |
| Few midpoints, other values on grid | 1,891 | 112–114 | 7,395 | 443–535 |
| All midpoints, varying values | 1,891 | 2,970–3,072 | 7,395 | 12,676–12,926 |
| One repeated midpoint | 1,891 | 2,905–3,043 | 7,395 | 11,719–12,222 |
| Grid points or nearby non-midpoints | 1,891 | 0 | 7,395 | 0 |

For zero-query sources the old whole-group filter also passes, so the zero
linear-work result is not unique to the repair method. Direct T's many zero
operands on grid-aligned inputs are recorded separately and can support
stronger skipping controls.

For K256/seed17/balanced, repair has 720 row-query terms and 134 column-update
terms. Its 854 scheduled terms comprise 705 shift-class terms, 98 small
multiply terms and 51 zero-operand terms. Direct T uses power-of-two
coefficients; these categories must not be assigned equal physical prices.
Direct transformed R visits 10,768 terms on this operator, versus 7,395 for T.
Eliminating residual state can therefore increase the static operator density.

Many queries in the few-midpoint pattern multiply zero trial errors. The
current implementation still visits those coefficients. It does not implement
a joint nonzero-error/source-mask restriction or prune all unneeded correction
destinations. Those are stronger follow-up controls, not measured gains here.

## The simpler control matters

At K128 the interval and support-mask methods have identical linear-work
ledgers on every frozen source. At K256 they differ only on the three
all-midpoint cases: interval refinement saves 2, 2 and 24 terms respectively.
The other large cases match exactly.

The interval path also performs 2K endpoint quantizations, K bound products
and K prefix-maximum updates, in addition to the trial and exact queries.
The fused mask path performs K margin/radius tests, avoids endpoint
quantizations and needs no prefix maximum. Both scalar ledgers are retained.
Without hardware prices this is not a universal dominance proof, but these
data provide little reason to prefer the more general filter in this family.

## Scope and next decision

The current result supports exact selective recovery with a priced, bounded
reference representation. The boundary-support theorem predicts where work
can be omitted; the finite corpus checks that prediction and its controls.
The general proofs remain hand arguments, not machine-verified theorems.

The operators and source patterns are constructed, not samples from trained
networks. Static preparation, norm eligibility, useful reference quality,
source-range variation, source retention, dual row/column layout and target
service remain unresolved practical questions. Dense boundary cases must use
a different plan or accept the extra work. No accelerator cycles or energy
are inferred from Python or hosted wall time. This is a supporting component
of a broader research approach, not a complete inference optimization.

## Reproduction and complete preservation

Frozen source: `c24a6a3ab03d3cefab283aedba8de3d6c548c9ad`.
Tag: `research/code-space-repair-source-20261215`.
[First hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49478827011),
job 152316970855, attempt 1, succeeded without a retry or local numerical run.
Python 3.12.16; pinned checkout/setup actions; standard Ubuntu CPU; standard
library only; no models, packages, GPU, cache, artifact upload or paid runner.

Producer: wall 9.81 s, CPU 8.26+0.02 s, peak RSS 37,808 KiB. Independent audit:
wall 4.64 s, CPU 4.52+0.01 s, peak RSS 38,760 KiB. These are verification
resources only.

Complete operator definitions, small rows, large coordinate traces, both
controls, independent audit, source hashes and hosted log are retained in
[statistics/2026-12-15-code-space-repair](statistics/2026-12-15-code-space-repair/index.json).
The six-member ZIP is 398,101 bytes with 6,390,851 uncompressed bytes;
SHA256 `bbff4a7b3d75c9b7e70c7451774e49f09c4e112245501942736e4a0b40915c70`.
