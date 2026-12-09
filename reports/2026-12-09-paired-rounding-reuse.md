# Paired stochastic rounding: scalar agreement versus native vector reuse

The bounded question is whether coordinated rounding of matched CFG operands
can materially increase **whole K256-vector** reuse beyond an existing
round-to-nearest/even (RNE) control. This is a source/code opportunity gate,
not an implementation of a runtime sampler or a neural-quality experiment.

## Why covariance and reuse need separate objectives

For two unit-grid source values 0.9 and 1.1, preserve upward-rounding
probabilities 0.9 and 0.1. Let r be the probability that both round upward.
The feasible interval is 0 <= r <= 0.1. Code equality has probability 0.9-r;
the expected squared rounding error under coefficients (3,-2) is 2.25-12r.

| Fixed-marginal policy | Equal-code probability | Weighted error MSE |
|---|---:|---:|
| Covariance-optimal, r=0.1 | 0.8 | 1.05 |
| Agreement-optimal, r=0 | 0.9 | 2.25 |
| Deterministic RNE, different marginal law | 1 | 0.25 |

The first two rows demonstrate a tradeoff, not superiority over RNE. Classical
coupling theory already gives these scalar optima. CoSR applies covariance
optimization to operator risks; Diff4Diff already treats correlated CFG errors
and their downstream propagation. These principles are not new claims here.

Whole-vector coupling is different again. Four Bernoulli coordinates with
probabilities 1/2 in one product law and 51/100 in the other have maximal vector
agreement 98485203/100000000. Independent coordinatewise maximal coupling gives
96059601/100000000. The exact 256-entry joint oracle checks both full marginals.
A scalar-match product alone would underestimate what a vector sampler can do.

## Existing source corpus and controls

Reuse twelve saved LTX-Video 0.9.7-dev operands: original nine-frame 256-square
clip, seed 247019, guidance 3, steps 0/49, blocks 0/23/47, attention-output and
FFN-output projections. Each has 128 genuinely aligned tokens per CFG branch,
with K4096 or K16384. No model is loaded and no capture is repeated.

Quantize represented BF16 inputs into E4M3FN with containing power-of-two
scales per K256 group. Compare independent branch scales and a common pair
scale. Preserve the same scalar bracketing supports when changing dependence.
Codes are unscaled FP8 values: a reused partial product can receive each
branch's current scale afterward. This representation is already used by the
earlier unscaled-code reuse controls; it is not introduced here.

RNE already supplies 4096 exact vector hits. The strong baseline therefore
costs 118784 input issues rather than the raw 122880, per N128 receiver panel.
For an optimistic incremental bound, keep every RNE hit and grant free ideal
coupling only on misses. Actual hybrid quality and controller costs are not
established by that favorable accounting.

## Two bounds with different scopes

If one lane's two positive code supports are disjoint, no coupling preserving
those supports can make the complete vectors equal. This requires no
within-branch independence assumption.

For the stronger statement, fix a product SR law in each branch: coordinates
are independent marginally, while dependence between branches is arbitrary.
Let P and Q denote these vector laws. Their maximum agreement is the shared
mass sum_z min(P(z),Q(z)). It cannot exceed either branch's probability of
lying in the common support. Products of scalar affinities supply another
numerical diagnostic.

For a conservative calculable ceiling, enlarge scalar support probabilities
upward onto a 1/256 grid. Multiply the integer numerators exactly and round
each complete product upward to a power of two. Sum these dyadic ceilings
using exact fractions. The scalar enlargement is checked independently on
all 67011 possible normalized BF16 values in the declared containing-POT
domain, including tiny complementary probabilities. Integer aggregation then
avoids treating floating underflow as an impossible event.

## Executed result

Each mode contains 61440 paired K256 vectors, from the same twelve inputs.

| Scale policy | Additional support-only ceiling | Numerical product-law estimate | Conservative product-law ceiling |
|---|---:|---:|---:|
| Independent branch scales | 7.1391% | 0.05536% | 0.1263288% |
| Shared pair scale | 7.1904% | 0.05576% | 0.1270191% |

All percentages use the 118784-issue RNE-reuse baseline; ceilings are rounded
upward in the table. The conservative
additional expected issue ceilings are exactly
659963368991699/4398046511104 and 663569743245299/4398046511104 respectively.
Both fail the prespecified 1% opportunity gate before charging any observer,
random generator, pairing, replay, weight programming or result retention.

This parks product-law **whole-vector** reuse on this corpus. The support-only
bound is much looser, so the result does not reject every within-branch
dependent rounding law. It also says nothing decisive about codecs that exploit
individual matching lanes. Source layouts, finite sampling cost and model
quality remain separate questions.

The fixed array interface remains 256 input bytes and 128 FP32 returns; M is
streamed. These issue counts are not measured chip cycles, MAC energy, whole-
network savings or evidence that compression reduces the decoded array ports.
Scalar zero/match percentages must not be substituted for legal vector reuse.

## Sources and reproducibility

Closest primary mechanisms: [CoSR](https://arxiv.org/html/2612.10972v1),
[Correlated Quantization](https://proceedings.mlr.press/v162/suresh22a.html),
[maximal coupling, Section 4.1](https://utstat.toronto.edu/craiu/Papers/cm_disc.pdf),
and [Diff4Diff, Appendix A.3–A.4](https://arxiv.org/html/2611.36272v1).
The elementary support/covariance bounds are applications of known mathematics.

[Complete statistics and replay](statistics/2026-12-09-paired-rounding-reuse/README.md)
preserve both versions and every vector record without duplicating captures.
Independent Torch bracketing and exact-probability checks replay all 122880
mode/vector records. This is one short source corpus, not twelve independent
networks, a complete generation trajectory or an end-task quality result.
