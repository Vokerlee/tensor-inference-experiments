# Paying for source geometry does not yet repay the confidence test

Follow-up: the [generic post-candidate baseline](2026-12-12-protected-residual-screen.md)
uses the classical `Var(U)<=2 mu²` inequality without buying an operator bound.
It was absent from the four controls below and performs better. Their failures
therefore do not exclude all available-information post-candidate gates.

A source-residual Gram improves a variance-sensitive error bound but does not
make the primary precision controller useful on these cases. At RNE, 5% and
the previously declared whole-invocation union allocation, the paid source-Gram
rule admits **0/16 banks on every saved SANA group**. Its unweighted issue index
is **1.805485** relative to one high pass. This is a negative opportunity result,
not a hardware energy measurement or a selected practical PhD algorithm.

## Actual execution

[Run 48872137254](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48872137254)
passed seven tests without warnings at source
`4e29b51935cc6c1b1c74c8ec7f7117a0b9e05a47`, tag
`snapshot/geometry-priced-admission-2026-12-11`. The independent auditor replayed
34,304 ordered FP32 Gram output words, 4,096 admission decisions and 12,288
issue/program values. Tests include complete small two-probe sign populations,
an exact hand comparison, source-format/range and zero-target boundaries,
geometry OFF and the cost of rejected candidates and dynamic Gram weights.

The [complete 116,301-byte capsule](statistics/2026-12-11-geometry-priced-admission/)
contains every case and control. No weights, model, activation capture or random
bank were added. All eight groups and sixteen old sign banks are retained.
Only fixed RNE candidates belong to this exact-BF16-residual mechanism; the
previously measured inexact stochastic residuals are outside its stated class.
No local numerical job, import, test, build or parameter fetch was performed.

## A different observation and decision contract

The earlier two-norm gate acquired error and reference norms before running
the candidate. Here the **complete candidate is computed first**, so its own
norm is available. If Y is the reference, Z the candidate and E=Z-Y in the
declared ideal model, then

`||E||F <= epsilon/(1+epsilon) * ||Z||F`

is sufficient for relative reference error at most epsilon. This standard
triangle implication removes a separate reference-norm query. It also makes
fallback more expensive: the rejected complete candidate must be paid.

Let mu=||E||F² and acquire fixed-count sign energies Ui=||E ri||². Under
conditionally independent uniform sign coordinates and independent probes,
the classical quadratic-form variance obeys `Var(Ui) <= 2 L mu` for a known,
probe-independent `L >= ||E||2²`. The off-diagonal variance identity and the
two-moment lower-tail argument are established mathematics, not new theorems.
Foundations are the existing canonical reviews of
[Avron–Toledo](https://www.cs.tau.ac.il/~stoledo/Bib/Pubs/randomized-trace.pdf)
and [Zubkov](https://www.mathnet.ru/rus/tvp2078).

For target `T=(epsilon/(1+epsilon))² ||Z||F²`, observed upper mean a<T,
`p=T/(T+2L)` and `q=a/(T+2L)`, the fixed-count null mu>=T has CDF bound
`exp(-s*KL(q||p))`. Monotone CDF inversion yields the admission test. Count
s=63 is fixed; no post-observation count optimization or Gaussian projection
law is substituted. Saved PCG64 banks are numerical diagnostics, not a proof
of a native iid random generator or safe reuse under feedback.

The actual saved direct residual projections and their known-step arithmetic
radii give an upper observed energy. Source norms, threshold and logarithmic
gate are still diagnostic scalar arithmetic; this screen does not certify
their finite implementation or bridge ideal products to served kernels.

## What geometry is purchased

Write D=Q-X and E=D W^T for the fixed homogeneous W8 receiving products.
The controls are:

| Control | Operator-error bound | Status |
|---|---|---|
|Source Frobenius|GammaW * ||D||F²|Source reductions, no source Gram|
|Source native Gram|GammaW * GershgorinUpper(D D^T)|Paid narrow Gram and rounding allowance|
|Weight spectral|Numerical ||W||2² * source-Gram bound|Unpaid spectral metadata control|
|Actual error operator|Numerical ||Z-Y||2²|Unpaid complete-error oracle|

GammaW is the previously validated upward FP32 static Gershgorin descriptor.
For an ordered FP32 source Gram Ghat, the modeled allowance is
`gamma_(2K) * ri * rj`, with outward ri>=||Drow_i||2. Its absolute row sums
plus these allowances bound the ideal source spectral norm. Exact dyadic
scalar reductions and upward FP32 descriptors are used as offline diagnostic
oracles. They are not a proposal for rational arithmetic on chip. Domain
checks require exact BF16 residuals, a normal product lattice and finite
ordered accumulation. Native norm/gate implementations remain future work.

The producer uses sequential K updates of outer products. The independent
checker uses row-wise FP32 cumulative sums and compares every output word.
It independently reconstructs candidate/source data, uses integer dyadic
source norms, checks scalar descriptors and replays all tails and prices.

## Reused observations and complete-candidate prices

For P=N128 output panels and low/high issue ratio lambda, the direct residual
observer takes one high panel with the inherited two-plane, 63-direction bank.
The source Gram takes ceil(Mgroup/128) additional high panels. With nominal
preparation f=63/Minvocation and total observer issue fraction h, prices are

`accepted = lambda+h+f`, `rejected = 1+lambda+h+f`.

For the SANA source-Gram case they are 0.805485 and 1.805485. Omitting the
Gram gives 0.694374 and 1.694374, before other costs. ConvNeXt P2 has no
profitable accepted case and switches observation off before target work.
Computing research controls on the host does not change this target OFF rule.

The declared batched programming scenario includes full K padding. Dynamic
Gram RHS depends on the source group and costs a padded BF16 view of
**753,664 bytes per SANA group**; it is not amortized as immutable weights.
Both low/high main traversals, static probe programming and homogeneous/mixed
completion bounds are retained. The model credits no smaller weight encoding.
Vector reductions, a complete schedule/capacity proof, bank ports, setup costs
and actual RHS rate are not validated. Therefore even favorable indices
would only be an opportunity, not an energy result.

## Primary result and unfavorable controls

At 5% and union allocation delta=0.01/64, admitted banks out of sixteen are:

| SANA group | Source Frobenius | Paid source Gram | Weight spectral oracle | Actual-error oracle |
|---|---:|---:|---:|---:|
|02|0|0|16|16|
|03|0|0|15|16|
|04|0|0|0|16|
|05|0|0|16|16|
|06|0|0|0|16|
|07|0|0|16|16|

Their issue indices are respectively **1.694374, 1.805485, 1.149235 and
0.694374**. The first two are the available-information controls; the last
two use unpaid information. Under selected-group delta=0.01, the weight
spectral control reaches 0.982568 before programming. At declared programming
price 0.1, that control instead costs 1.075603–1.085889. Thus even this small
favorable control does not survive the recorded programming sensitivity.

The actual-error oracle remains favorable, but requires unavailable complete
error geometry. It identifies an information opportunity, not a selector.
The source-Gram operator bound is genuinely smaller than source Frobenius;
its primary failure is not caused solely by the price of acquiring it.
Even free acquisition would leave zero admissions under that same test.

All four tolerances, both risk scopes, all banks and all programming-price
controls are retained. The six unweighted groups are not a workload law.
Only one selected 16-row SANA group per original M1024 invocation is observed;
the other 63 groups are not cloned. Numerical operator oracles and inherited
FP64 output differences are not finite served-kernel certificates.

## Consequence for the research direction

This experiment changes both the confidence information and the cost of
fallback. Paying for an isotropic source spectral bound is still insufficient
here because separately bounding source and weight operators loses their
alignment. Another fitted threshold or a cheaper implementation of this same
failing bound is not justified by these data. Future work needs a different
information mechanism or explicitly different quality contract. The exact
trace argument, source-Gram arithmetic and negative controls remain reusable.
