# Source resolution and universal precision order: first finite gate

The first hosted gate passed for 15 source/quantizer precision pairs,
120 fixed receivers and all 815,616 retained source-pair error contrasts.
Independent direct products agreed with codebook/Gram production. Forty-one
failing-row witnesses, five rank-exception fixtures and six damaged units
were checked. This is finite evidence for a mathematical generalization,
not a proof for every receiver or an established novelty/energy claim.

## The question and predicted structure

Consider independently varying source coordinates on a normal binary grid
`X_b = {1, 1+delta, ..., 2-delta}`, where `delta=2^(1-b)` and `b` is the
number of source significand bits. Compare nearest-even rounding to `p`
and `p-1` significant bits, with `3 <= p <= b-1`, fixed scale zero and
the endpoint two permitted. There is no clipping or flush-to-zero.

For the same receiving matrix `V`, compare exact decoded-value squared
output errors relative to `V*x`. With `G=transpose(V)*V`, the candidate
universal ordering criterion is

`G[i,i] >= h * sum(j != i, abs(G[i,j]))`, where `h=2^(b-p-1)`.

The earlier fixed BF16/E4/E5 coefficient eight is one parameter instance.
The proposed condition quantifies how receiver coupling and source
resolution interact. A constructive violating source is available whenever
a row margin is negative. The finite gate checks this criterion only for
the declared receiver family; the general derivation remains a separate
mathematical obligation.

When `h>1`, the criterion implies strict diagonal dominance on nonzero
columns and hence a rank restriction. At `h=1` it is only weak diagonal
dominance, so that rank argument does not apply. Both quantizers still
discard source bits. This is an important premise, rather than a universal
claim that a contracting matrix always reverses precision order.

## A simple observed distinction

Keep the receiver `[1,1]`, fine precision four and coarse precision three.
For the five-bit source grid, the complete two-coordinate source domain
passes the ordering check. For the six-bit source grid it fails: the
constructed source `(45/32, 50/32)` gives fine squared output error `9/1024`
and coarse error `1/1024`. The finer source grid permits an additional
rounding pattern that the coarser source class excludes.

Both source classes are subsets of finite BF16 values. This example does
not establish that a neural layer's activations fill either Cartesian
domain or that the reversal is frequent. A producer relation, changed
scale, clipping or a different tie rule can change the admissible patterns.

## Complete corpus and independent control

- All 15 pairs with `b=4..8`, `p=3..b-1`, retaining complete scalar rounding
  tables and the attained residual-pair alphabet.
- Eight two-input receivers for each pair: identity, null column, rank one,
  positive/negative equality boundaries, strict violation, orthogonal stack
  and zero. Every lexicographic source-pair contrast is retained.
- Every failing row's complete constructed source, fine/coarse codes and
  errors; full profiles determine the first negative source independently.
- A 256-input/128-output disjoint pair-sum fixture for every parameter pair,
  retaining all source/reconstructed values and 128 receiving errors.
  Five fixtures exercise the `h=1` rank exception. This does not exhaust
  their full 256-dimensional source domains.
- Six rejected corruptions: scalar tie, row margin, contrast profile,
  constructed source, falsely applied rank obstruction and missing receiver.

Producer rounding enumerates the finite codebook and computes Gram quadratic
forms. The auditor imports no producer code: quotient/remainder implements
nearest-even rounding, and errors are multiplied directly through `V`.
All values are exact integers in declared dyadic source units. Computing
a full Gram matrix is not proposed as a cheap hardware runtime observer.

## Integrity and scope

All three source files and the protocol were frozen before the first hosted
push at `3733010e11969c8b1e860d3845250ce3c4f93688`, tagged
`research/source-resolution-order-source-20261215`. Protocol SHA-256:
`4640dd2226a675836d8539748b9d8a338c7d113695747c8fc14c3f12117fe9a9`.

[Run 49396480304](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49396480304)
passed on attempt one. Producer/auditor user CPU times were 1.12/2.96 seconds,
wall times 2.31/2.97 seconds and peak RSS 23,732/25,932 KiB. These are different
verification tasks, not target throughput or a speed comparison.

[Complete evidence](statistics/2026-12-15-source-resolution-order) includes
the full hosted log, manifest and five-member ZIP. The 104,983-byte capsule
preserves 2,712,780 raw bytes, including all contrasts and damaged units.
ZIP SHA-256: `5e231f2df28f7489d856202ec269fc0a0a93c253fb41995f38a3f7429eeebb81`.
The gate used pinned Python 3.12.16/stdlib on bounded standard hosted CPU,
without models, packages, caches or artifact uploads. No local numerical
execution, source changes after results, or rerun of the older gate occurred.

This is a supporting classification of replacement quality. It does not
authorize assuming native `p=6/7` FP8 modes, changing the receiver between
comparisons, identifying decoded products with unspecified accelerator
arithmetic, or inferring energy savings. The E4/E5 parameter case uses two
eight-bit formats with the same issue geometry. Existing product-aware
rounding and robust quadratic-analysis literature remain mandatory priors;
the generalization's scientific priority and practical use remain open.
