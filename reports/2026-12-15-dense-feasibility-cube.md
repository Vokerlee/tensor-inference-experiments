# Dense full-rank and SPD precision feasibility profiles

The first frozen gate passed three dense 128-by-128 configurations, all 136
input patterns, 1,856 complete rounding/precision profiles, 254,976 exact
integer dot-product checks, 792 query pairs and eight rejected damaged units.
Two configurations are symmetric positive definite (SPD), with condition
number below 89 and a fixed relative output-norm tolerance of 1/24.
The six-mode SPD configuration realizes all 64 feasibility patterns under
one fixed matrix. Thus full rank, positive definiteness and this conditioning
bound do not by themselves establish monotonic accuracy with bit width.
This is a finite constructed family, not evidence about trained-network
frequency, task accuracy, scientific priority or accelerator energy savings.

## What changed from the earlier construction

[The earlier gate](2026-12-15-precision-feasibility-cube.md) used replicated
receiving rows and had deficient rank. Here every coefficient is nonzero,
every input is positive, and each actual decoded matrix has rank 128.
One configuration adds a diagonal stabilizer to the earlier receiving map.
The other two use an identity plus a positive rank-one term, so their
positive-definite structure and eigenvalues can be checked exactly.
The first family has no inherited conditioning or relative-error claim.

For each fixed matrix, source patterns share the complete source histogram,
each mode's quantization-error histogram and source squared error, and the
ordered coarsest reconstruction. Only positions of source values change.
Nevertheless, all combinations of accepted and rejected catalog modes occur.
The common absolute budget is fixed within each configuration. For the SPD
configurations, the same patterns also occur under a fixed relative norm
tolerance; every reference coordinate is bounded away from zero.
Nearest-even rounding and positive truncation are checked separately and
agree on this restricted family. An exact-operand eight-bit fallback is
always accepted. These logical precision modes are not native array modes.

The fixed catalogs are `(2,3,4,5,6,7)` for the row-plus-diagonal and first
SPD configurations, and `(3,5,7)` for the second SPD configuration. Their
64, 64 and eight patterns exhaust the declared corpus, not every possible
catalog or input. The relative criterion is whole-vector Euclidean error,
not the fraction of outputs exceeding a coordinatewise relative threshold.

## Independent finite-word checks

The producer evaluates every coefficient in the full dense product. It uses
standard IEEE binary32 separate products and additions in forward and
reverse order; it does not substitute a structured-matrix shortcut.
All matrix, input and reconstruction BF16 words and both complete 128-word
output vectors are retained for every profile.

The auditor imports no producer code. It decodes BF16 words into integer
units, performs direct dense integer products, constructs binary32 words
independently, and checks all output losses, statistics and acceptance flags.
Exact modular elimination of each decoded matrix records pivots, swaps and
a nonzero determinant modulo 1,000,000,007. This certifies rank over the
rationals without a numerical-rank tolerance. SPD structure, eigenvalue
metadata and the conditioning bound are checked separately from rank.

For every dot product, retained certificates check a common power-of-two
product unit and an absolute-sum bound sufficient for exact standard FP32
accumulation in any order. Only forward and reverse orders are executed.
The certificates instantiate this sufficient condition for the finite
corpus; general proofs and physical arithmetic conformance remain separate.

The source-derived parity encoder answers every early and late query from
the actual recorded budget decisions. Its L-bit retained state is lossless
over this promised source family. It is not compression below source
information, a general neural controller, or a zero-cost acquisition claim.

Eight complete damaged units are retained: a zero matrix coefficient, a
rank-one matrix without its stabilizer, an altered source histogram, forward
and reverse output words, a relative acceptance flag, retained query state
and conditioning metadata. The independent auditor rejected each one.

## Provenance and resources

All three sources were frozen before the first hosted push at
`c5a5d53aa062be0b2448eff883a78ac8f51755bd`, tagged
`research/dense-feasibility-cube-source-20261215`. Protocol SHA-256:
`1f23124d196faf48c1bec56f9aef61d59950f5d8bdd9a306d3d6336654ee2b46`.
[Run 49420683959](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49420683959)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-dense-feasibility-cube)
preserves the complete six-member ZIP, full hosted log and source/member-bound
manifest. The 185,332-byte capsule preserves 14,215,133 raw bytes. SHA-256:
`0608c7d0e46b16ab82ada6d5e8c1ca437397e500d1799cdd9150577480634382`.
No raw duplicate was retained. The SPD configurations contribute 960
relative-error profiles, including both rounding rules and their fallbacks.

Producer/auditor CPU user times were 14.62/4.56 seconds, wall times 15.56/4.59
seconds and peak RSS 54,780/94,252 KiB. These are different verification
tasks, not a speed comparison or target times. Python 3.12.16/stdlib ran on
standard hosted CPU with limits of 180 CPU seconds, 210 wall seconds and
512 MiB virtual memory per process, plus a ten-minute job limit. No models,
additional packages, caches, artifacts, paid hardware or local numerical
execution were used.

## Interpretation and limits

The result removes rank deficiency and a zero-reference explanation from
this example. It supports analyzing receiving geometry and query-specific
observation, rather than assuming a source statistic or bit-width ordering
alone determines admissibility. It supplies no practical general-network
selection algorithm and no occurrence estimate. Native arithmetic, actual
mode catalogs, the error contract and paid data acquisition must accompany
any transfer. Existing functional coding, information bounds and robust
optimization remain prior scientific apparatus; this construction alone
does not establish a new general theory.
