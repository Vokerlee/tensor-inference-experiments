# Directed precision order: finite sharp-boundary verification

The first frozen gate passed all 936,896 source contrasts in 348 small
configurations, 31,568 integer-pair comparisons, 16 complete sign families,
94 failed-row attaining records with 188 coarse queries, and nine retained
corruptions. Four dense BF16 witnesses also passed 2,304 independently
checked dot products. The result supports a proposed exact floor-rounding
criterion on the declared finite corpus; it is not a general proof, a
trained-network observation or an accelerator performance result.

## Question and criterion

A finer reconstruction has smaller source error, but its receiving matrix
can change cancellation. The question is when every allowed source still
has receiving squared error no greater at precision p than at q<p.
For independent positive b-bit source coordinates in [1,2), fixed uniform
floor quantizers without clipping, and exact decoded linear products, the
candidate condition compares each diagonal of the receiver's Gram matrix
with `2(1-2^(p-b))` times that row's sum of negative off-diagonal entries.
The Gram matrix is formed from column inner products. Its preparation is
analysis work, not a proposed additional runtime matrix multiplication.

The corpus explicitly checks receivers on the criterion boundary and on
both sides. For example, with b=7, p=5 and q=4, receivers with rows
`[5,-4];[0,6]`, `[6,-4];[0,6]` and `[7,-4];[0,6]` have respectively
negative, zero and positive first-row margins. Complete source enumeration
finds a negative receiving contrast only in the first case. Its recorded
attaining source also defeats q=2 and q=3. Full contrast arrays, not only
these examples or summary counts, are retained.

## Source signs and complete corpus

The two-coordinate corpus covers all ordered Cartesian sources for b=4..7,
every 2<=q<p<b, eight fixed receivers and three boundary receivers for each
pair. The three-coordinate corpus uses b=4..5, four fixed base receivers
and all eight column-sign combinations. The declared loops also include
b=3, which has no admissible q,p pair and contributes no configuration.

For known signs, the positive-source criterion applies to the receiver
with those column signs. Requiring validity for every sign instead uses
the entire absolute off-diagonal row sum. All 16 complete sign families
check this distinction. Positive-only and arbitrary-sign results must not
be substituted for each other.

The integer-pair lemma is checked independently for every declared b=4..8,
p,q and allowed fine residual/coarse increment. There are 35 parameter
rows and 31,568 complete pair gaps. All gaps are retained. The producer
forms diagonal/cross differences; the auditor evaluates a separate quadratic
objective difference. This check is for integer lattice shifts, not arbitrary
continuous shifts or a joint floor/ceiling coarse-code oracle.

## Dense receiving matrix close to an isometry

The additional fixed 128x128 matrix has diagonal one, first-row/column
off-diagonal entries -2^-8, and every other off-diagonal entry 2^-16.
All coefficients are nonzero BF16 values. Its symmetric perturbation from
the identity has a sufficient exact rational norm bound below 1/20, giving
positive definiteness and condition number below 21/19. This condition
number comes from the stated analytical bound, not a numerical SVD.

For b=8 and each p=3,4,5,6, the explicit positive source has smaller source
error at p but larger receiving error than at every declared coarser q.
All ten pair comparisons pass. The same Gram criterion predicts universal
order at p=7; that statement is checked by exact margins, not exhaustive
enumeration of 128-dimensional sources. No arbitrary feasibility cube or
common relative-tolerance claim transfers from the separate SPD experiment.

The producer evaluates every coefficient with standard binary32 products
and forward/reverse additions. Every BF16 input/reconstruction/matrix word,
full FP32 output vector and exact squared loss is retained. The independent
auditor decodes integer units, performs dense integer products and rebuilds
IEEE words. Every recorded dot-product absolute-sum certificate satisfies
a sufficient any-order exactness condition. Only two orders execute; general
carrier proofs and non-IEEE native-unit conformance remain separate.

## Independence, provenance and costs

The small-case producer computes actual receiving products. Its auditor
imports no producer and uses independently reconstructed residues and Gram
quadratic forms. It verifies every source contrast, minimum, failed-row
attainer, coarser query, sign family and declared configuration. Nine full
damaged units test Cartesian coverage, coarse gap, Gram entries, boundary
prediction, attaining source, sign coverage, matrix word, output word and
exact-accumulation certificate.

All three source files were frozen before the first hosted push at
`e3ee6bf2c38f17399e50d273fbc7f57d60221096`, tagged
`research/directed-precision-order-source-20261215`. Protocol SHA-256:
`569af27bbe963932ad878b42a329f2afa42bb8f226e81fbebfd4c1e25221019b`.
[Run 49423635471](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49423635471)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-directed-precision-order)
retains the complete nine-member 187,140-byte capsule, full hosted log and
source/member-bound manifest. The capsule preserves 4,125,770 raw bytes;
SHA-256 `ef0a4a5d61ce4b433687f20b75210c9946fd83a4a37c9cd09ff30dbbf991accc`.
No raw duplicate was retained. Producer/auditor CPU user times were 3.70/2.10
seconds, wall times 3.74/2.13 seconds and peak RSS 21,216/38,828 KiB. These
are different verification tasks, not speed comparisons or target times.
Python 3.12.16/stdlib ran on standard hosted CPU with limits of 180 CPU
seconds, 210 wall seconds and 512 MiB virtual memory per process, plus a
ten-minute job limit. No models, extra packages, caches, artifacts, paid
hardware or local numerical execution were used.

Generic diagonal-dominance/conic machinery is prior scientific apparatus.
Any distinct contribution must concern the exact source/rounding-specific
realizability boundary and a useful consequence beyond repackaging it.
Practical mode selection also requires paid observation, preparation,
invalidation and fallback under the actual hardware arithmetic and mode
catalog. This finite gate establishes none of those costs or benefits.
