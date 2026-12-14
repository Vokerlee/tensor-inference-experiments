# FP8 squared-budget triage: first independent finite gate

The first hosted gate passed. An independent finite-codebook oracle checked
all four verdicts of a scale-independent source summary: accept, refuse,
refine and uncovered. The deliberately constructed BF16 boundary still
requires refinement and fails the exact FP8 error test. Eight corrupted
records were rejected.

This is finite implementation evidence for a decoded-value error contract.
It does not establish hardware energy savings, faster inference, neural-network
quality, a general proof or scientific priority.

## The query and the information retained

The source contains finite BF16 values. For a fixed floating precision, the
summary retains count `n`, maximum magnitude `M`, source energy `S`, and the
squared error `R` of nearest rounding to that precision with unrestricted
exponent. These are exact rational quantities in this reference prototype;
their widths and arithmetic are not free hardware registers.

A query supplies a power-of-two scale and a relative source-error tolerance.
For a covering FP8 codebook with gradual subnormals, grid step `h`, and no
clipping, the error is bounded by `R <= E <= min(S, R + n*h*h/4)`.
The summary accepts if the upper bound meets the budget, refuses if the lower
bound exceeds it, and otherwise requests a source replay. Noncoverage is a
separate outcome. Scale exponents `[-160,160]` are a prototype resource guard,
not a claim about a target ISA's scale range.

The implementation counts source decoding, intrinsic projections, precision
rounding and squared contributions. It performs no scaled-codebook casts
inside the summary, but intrinsic rounding itself is real work. The producer's
evidence oracle and its actually replayed refinement provider have separate
ledgers. Operand encoding remains necessary before a matrix multiplication.

## Complete frozen cases

| Preserved object | Independently checked scope |
| --- | --- |
| Exhaustive small sources | All 364 words of lengths 0–5 over `{0, 1, 17/16}`. |
| Named sources | 23 fixed groups: the boundary, zero padding, equal-count/range/energy credit controls, signed BF16 extremes and 128/256-value patterns. |
| Format/source rows | 774 complete rows for E4M3FN and E5M2, with summary and four merge variants. |
| Scale/tolerance queries | 6,328, retaining all bounds, verdicts, exact errors, reconstruction words and refinement replays. |
| Invalid API operations | 36 atomic rejections checked against complete before/after state. |
| Corruptions | Eight rejected changes to upper bound, intrinsic error, boundary admission, count, coverage, rounding work, reconstruction or source identity. |

The recorded verdicts are 2,272 accept, 3,634 refuse, 254 refine and 168
uncovered. These counts describe the deliberately chosen verification corpus;
they do not estimate the refinement rate on neural activations.

The producer recorded 3,894 intrinsic projections in its main source records,
54,744 scaled casts for complete evidence and 1,836 additional source reads
and casts by the refinement provider. These serve different tasks. Dividing
them would not give a meaningful speedup: source groups are reused across
multiple verification queries, merge tests do extra work, and ordinary known-
scale execution has a much stronger direct baseline.

## The boundary that prevents an unsafe simplification

The thirteen-value E4 source has one `17/16`, two ones, three halves, one
quarter, three eighths and three sixteenths. Its source energy is exactly 4,
intrinsic squared error `1/256`, and least covering exponent `-8`.
At tolerance `1/32` its intrinsic error is exactly on the budget.

Appending the BF16 value `2^-18` leaves the maximum and scale unchanged.
That value is half of the scaled subnormal grid step and rounds to zero.
The recorded actual error becomes `1/256 + 2^-36`, while source energy is
`4 + 2^-36`. The intrinsic-only test would admit the source; exact FP8 error
exceeds the budget by `1023 * 2^-46`. The correct verdict is refine, followed
by refusal from the paid exact provider. Zero padding to 128 and 256 values
preserves this conclusion.

The earlier equal-count/range/energy source pair and its common continuation
also retain opposite exact admission results. Thus a passed flag cannot
replace a discarded squared-error credit. General proofs remain hand
derivations; this gate checks the retained instances.

## Independent checks, provenance and costs

The auditor imports neither summary nor producer. It constructs complete
finite OCP codebooks from exponent/mantissa fields and compares exact nearest
reconstructions, including subnormal ties and signed output words. Intrinsic
error is independently minimized over nearby grids of the requested precision with unrestricted exponent rather
than calling the summary's significand-rounding routine. It checks full
records and counters, not only the final verdict counts.

- [First run 49385236542](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49385236542),
  job `151994404000`, attempt 1, success; no numerical rerun or stimulus retuning.
- Source `d7c6be53afd33e0f3830cf3743503ab70b463a04`; immutable tag
  `research/fp8-squared-budget-triage-source-20261214`.
- [Complete six-member evidence ZIP](statistics/2026-12-14-fp8-squared-triage/evidence.zip):
  90,100 bytes; SHA256
  `10e0357d4df36e545d5b6f42a30a531f251c6bc028553e9e50239b0a7bca4565`.
- [Full hosted log](statistics/2026-12-14-fp8-squared-triage/hosted.log)
  and [source/member bindings](statistics/2026-12-14-fp8-squared-triage/manifest.json).
- [Core](../scripts/fp8_squared_budget_triage.py),
  [producer](../scripts/probe_fp8_squared_budget_triage.py),
  [independent auditor](../scripts/audit_fp8_squared_budget_triage.py).

Protocol SHA256:
`f8eeb423deb5ff60282078190d776c515cc284dde4d4f9465d7f84967bc05a5e`.
All-source freeze SHA256:
`483f0332b44e2a0d43a6b9233eb22d5206613a6dd5fcc358d4697387d14ae271`.
Four transitive sources/workflow were frozen before the first CI push.
No local numerical replay, models, packages, paid runners, caches or artifact
service were used. Earlier sources and evidence remain unchanged.

Python 3.12.16/Ubuntu 24.04 verification resources: producer/auditor user CPU
2.60/0.34 seconds, wall 3.13/0.36 seconds, maximum RSS 16,608/34,412 KiB.
The tasks differ, so these numbers are not a compiler-versus-reference
benchmark or target-device performance.

The useful next comparison is with direct known-scale error accumulation,
raw-source replay, a normal-range certificate and paid reuse over overlapping
views. Those alternatives have not been benchmarked by this gate. A small
algebraic uncertainty band alone is insufficient to claim an efficient policy.
