# Source--scale congruence: the criterion changes with the numerical contract

The first frozen hosted gate passed for 33 source/scale ratios and 198
receivers. It independently verified all 15,480 source/receiver cases and
56,118 joint adjacent-coarse reconstructions, 1,137 phase states, 45,659
ordered phase-pair gaps and 61 sharp witnesses. Four safe-family instances,
2,916 coarse-window choices, one counterexample and eight damaged units were
also checked. General mathematical proofs remain hand-derived. These finite
results establish neither scientific priority nor native hardware behavior.

## The question and source contract

Let the source step be `delta=1`, the fine step `Delta=A/B`, and the coarse
step `2*Delta`, with positive coprime integers `A,B`. Fine quantization uses
nearest-even rounding without clipping. A receiving matrix `V` measures exact
decoded-value squared error against `V*x`. Source coordinates are independent
integers over one complete common period. That period is `2*A` when `B` is
odd and `A` when `B` is even. This is an ideal uniform-source contract;
it does not automatically describe a complete BF16 binade or a trained tensor.

In integer units `eta=1/B`, a source is `B*n`, its fine code is `A*m`, and
residuals obey `r=A*m-B*n`, `s=r+A*k`. A coarse index is even, so `m+k` is
even. The proposed phase classification is:

| Scale relationship | Admitted residual/shift combinations |
| --- | --- |
| Odd `B`, even `A=2*h` | `abs(r)<=h`; odd `k` excludes the two endpoints |
| Odd `B`, odd `A` | `abs(r)<A/2`; both shift parities are possible |
| Even `B` (therefore odd `A`) | `abs(r)<A/2`; `k` and `r` have the same parity |

All recorded phase alphabets matched actual source casts. A finer nominal step
alone does not identify this alphabet. Source alignment and the tie rule matter.
For `A=1`, every source is fine-representable and its fine error is zero;
no diagonal-dominance criterion is needed in that identity case.

## Exact-class proposal and its limitation

Write `G=transpose(V)*V`. For odd `B` and `A>=2`, the proposed exact universal
order criterion is `G[i,i]>=gamma*sum(abs(G[i,j]) for j!=i)`, with `gamma=A/2`
for even `A`, and `gamma=A-1` for odd `A`. It asks whether fine rounding has
no larger receiving error than any jointly chosen coarse reconstruction for
every allowed source. The all-code sufficiency/necessity proof is hand-derived.
The gate checks complete adjacent-code oracles for the declared receivers;
it does not enumerate every receiver or an unbounded coarse lattice.

Every tested odd-denominator receiver agreed with the proposed criterion.
All 61 failing-row constructions produced admissible coarse witnesses with
the predicted contrast. The pair inequality supporting sufficiency was also
checked for every ordered pair in the bounded phase-state corpus.

For even denominators, the phase set is smaller. The same scalar criterion
can remain sufficient while losing necessity. The declared corpus retained
11 non-identity cases where it rejected a receiver that passed every adjacent
choice. Four additional identity-case disagreements are retained separately
in the manifest examples and are not counted as those 11 cases. None is a
failure of the stated odd-denominator hypothesis.

A stronger hand-derived obstruction uses `A=3,B=2` and
`V_L=[[L,1],[0,1]]`, for integer `L>=3`. Its Gram matrix is
`[[L*L,L],[L,2]]`. The proof bounds all coarse codes and shows universal fine
ordering, while the second-row dominance ratio `2/L` approaches zero. Thus no
fixed positive scalar dominance coefficient can be necessary for this class.
Zero cannot be sufficient either: `V=[2,1]`, source `(1,1)`, fine `(1.5,1.5)`
and adjacent coarse `(0,3)` have physical receiving errors `9/4` and zero.

The gate checks `L=3,4,8,16`, every source pair from `{0,1,2}` and coarse
codes with coefficients from `-4` through `4`. It verifies the completed-square
identity and proof branches on this finite window. That is evidence for the
proof, not an independent proof for every `L` and every unbounded code.

## Frozen coverage and independent controls

The 33 `(A,B)` pairs are fixed in the producer and auditor. Each uses six
receivers: identity, rank deficiency, signed equality boundaries, a violation
and an orthogonal control. Every fine loss, joint coarse loss, minimum and
first minimizer is retained in lexicographic source/menu order. Every admitted
phase shift from `-4` through `4` is retained; only odd-denominator non-identity
rows assert the pair inequality and exact criterion.

The producer rounds by quotient/remainder and evaluates Gram forms. The
auditor imports no producer code: it searches an explicit fine codebook,
rebuilds the adjacent menus, measures errors directly through `V`, and checks
phase gaps using both signed quadratic energies. Eight preserved damages test
source-period omission, the fine tie rule, phase omission, parity class,
coarse loss, sharp witness, safe-family loss and counterexample label.

## Provenance and resources

The three source files were frozen before the first hosted push at
`7ccc92d2f698bb7cb8cdda853ced6736f88f1482`, tagged
`research/source-scale-congruence-source-20261215`. Protocol SHA-256:
`ad5083f6a6cc6c30d305381191689137203e5498b1d470d435879db54b21c5f6`.
[Run 49410576532](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49410576532)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-source-scale-congruence) contains
the full hosted log, source/member-bound manifest and all seven ZIP members.
The capsule is 162,036 bytes and preserves 759,621 raw bytes. SHA-256:
`778538e45d9c218c408abe58ed095c7ac80f49149a9d70014253d3293219b81f`.
There is no retained raw duplicate.

Producer/auditor CPU user times were 0.14/0.23 seconds, wall times 0.17/0.24
seconds and peak RSS 19,652/25,900 KiB. These are different verification tasks,
not target times or a speed comparison. Pinned Python 3.12.16/stdlib ran on
standard hosted CPU with per-process limits of 180 CPU seconds, 210 wall
seconds and 512 MiB virtual memory; the job limit was ten minutes. No models,
packages, caches, artifacts, paid hardware or local numerical execution.

[Rounding properties](https://www.sciencedirect.com/science/article/abs/pii/S0377221714000988)
and [ellipsoidal underestimators](https://epubs.siam.org/doi/abs/10.1137/130929187)
are existing optimization apparatus, reviewed here only at publisher-abstract
level. New terminology or a dominance counterexample does not replace that
apparatus. A useful contribution needs a new sharp capability under explicit
source/code restrictions. Native scale division/reconstruction, restricted
source intervals, receiver-information cost, task quality and energy remain
separate research obligations.
