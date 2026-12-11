# Restore the generic baseline before paying for error directions

The subsequent [finite-kernel and native-scalar validation](2026-12-12-native-generic-gate.md)
raises the generic baseline's issue index to 0.996457. The tested fresh and
pooled preparation scenarios lose after programming costs, before a complete
vector schedule. The opportunity figures below retain their original scope.

The classical fixed-count error-norm gate, using the already computed
candidate's norm, outperforms the tested protected-direction variants on this
saved corpus. Its six-group unweighted issue index is **0.965207**. Including
fresh row-oriented preparation and a declared programming price of 0.1 gives
**0.983025–0.992139**. These small conditional margins precede unpriced native
scalar, layout and scheduling work; they are not measured energy savings.

The protected r2 pilot variant costs **1.062429** even before programming.
It remains an opportunity control with ideal paid adjoint answers, not a
completed native implementation. Neither this classical baseline nor its
application here is asserted to be a new trace-estimation theorem.

## Executed evidence

[Run 48878933128](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48878933128)
passed ten tests without warnings at immutable source
`0e244009f582dc29a14cb1f291d47568d24a0213`, tag
`snapshot/protected-residual-preparation-2026-12-12`. Independent replay checked
1,280 projectors, 10,240 decisions and 430,080 issue/program values.
The [complete 437,854-byte capsule](statistics/2026-12-12-protected-residual-screen/)
retains all bases, error singular values, controls, banks and prices.

No new weights, neural execution, activation capture or random bank was used.
Eight existing groups and sixteen old sign banks supply fixed RNE candidate
outputs, reference outputs and direct native residual observations with their
known-step radii. All four tolerances and both selected-group and invocation
union risk scopes remain available. No local numerical work was performed.

Initial nominal and column-preparation runs also passed and their complete
logs/results are retained. A source-only checkout initially omitted the new
preparation module; that collection failure and its subsequent fix are retained
separately. Every initial admission and nominal price array is byte-identical
to the final counterpart. Some floating bases, singular values and energies
differ at byte level; both runs passed independent eigenspace/energy checks.
No universal bit-identity claim is made for those floating factorizations.

## The missing strong control

For fixed candidate Z, reference Y and error E=Z-Y, let mu=||E||F² and
`T=(epsilon/(1+epsilon))² ||Z||F²`. The standard triangle implication makes
mu<=T sufficient for relative reference error at most epsilon. The entire
candidate is paid before its norm is available.

For independent sign vectors ri, Ui=||E ri||² has mean mu and
`Var(Ui)<=2 mu²`, without acquiring a source or weight operator bound.
The existing classical nonnegative two-moment majorant yields

`E exp(-theta Ui) <= 2/3 + exp(-3 theta mu)/3`.

Under mu>=T, replace mu by T in that decreasing expression and invert the
fixed-count CDF bound. The already-existing `lower_calibration` implements
the corresponding scalar threshold. This does **not** assert ||E||2²<=T
under the null. It uses a different, generic moment inequality. The prior
source-Gram comparison omitted this post-candidate combination; its zero
admissions do not exclude every available-information gate.

Native observation radii enlarge the measured residual norm before this
diagnostic gate. Scalar norms, calibration roots and decisions still use
diagnostic FP64 arithmetic. The iid sign model is a mathematical assumption;
saved PCG64 trials do not certify a native RNG or bank reuse under feedback.

## Protected directions and asymmetric queries

For a left basis Q with orthonormal nonzero columns,

`||E||F² = ||Q^T E||F² + ||(I-QQ^T) E||F²`.

The protected term requires an actual adjoint query at runtime. Here it is
computed from complete saved E as an **ideal answer with a modeled price**.
The practical basis uses only the first eight native observation directions;
the remaining 55 validate its residual. A separate unpaid control uses E's
leading left singular directions. Ranks 1, 2, 4 and 8 are fixed comparisons;
no per-input rank optimizer is presented. A split55 control prices the loss
of eight validation directions without any protection.

[Hutch++](https://arxiv.org/pdf/2010.09649v5) is direct prior for low-rank trace
variance reduction. Building a basis from ER is a rectangular range-finder
variant; it does not automatically inherit Algorithm 1's query-complexity
guarantee. The conditional residual argument needs validation independent of
basis construction. Native basis orthogonality and casting remain unvalidated.

For E=D W^T, forward queries use the prepared bank W^T R. An adjoint query
needs D^T Q followed by W times that source. The receiving adjoint costs r/m
of a complete high product because M rows stream. Source projection can use
vector work, or an additional small array product Q^T D. The latter costs
`r*ceil(m/128)*ceil(K/128)` issues and programs a changing D RHS. At m16,
K2880 and r2 these are 46 source-projection and 414 adjoint issues, plus
753,664 padded dynamic RHS bytes per group. No complete error GEMM is free.

The declared batched schedule pays low candidate weights, probe weights,
high adjoint weights and a later high fallback traversal if needed. Vector
source projection is explicitly an optimistic issue floor; its scalar FMAs,
residual projections, basis work and native query errors still need pricing.
Geometry OFF precedes work. Quality flags on an OFF control do not mean that
the target actually ran or accepted its candidate.

## Outcomes at 5% and invocation-union risk

The per-group risk is 0.01/64 for SANA. Admissions out of sixteen banks are:

| Group | Generic63 | Split55 | Top-error r2 oracle | Pilot r2 |
|---|---:|---:|---:|---:|
|02|16|16|16|16|
|03|16|11|16|16|
|04|5|0|15|7|
|05|16|16|16|16|
|06|1|0|13|3|
|07|16|16|16|16|

With nominal preparation, their array-projection issue means are respectively
**0.965207, 1.079790, 0.874929 and 1.062429**. The r4 pilot reaches 0.992985
before programming, leaving little margin. Rank8 is geometrically OFF and
costs the high baseline; its quality flags are not a free precision win.
All learned protected controls require native adjoint/basis work not supplied
by this screen. The exact-error basis is an unpaid information oracle.

The generic baseline is the strongest tested deployable-form information
control here, although its scalar/native implementation remains incomplete.
Always-low A8 has issue ratio 12/23 and meets the frozen local 5% test on
these eight captures. The controller does not beat that always-low corpus
cost; its purpose is a conditional accuracy contract on previously unknown
inputs. These captures do not establish population accuracy or failure rates.

## Preparation orientation is part of the baseline

For W[N,K] and R[N,s], the same bank can be prepared as R^T W or W^T R.
On K128/N128 high hardware the issue counts are

`row = s*ceil(N/128)*ceil(K/128)`,
`column = K*ceil(N/128)*ceil(s/128)`.

Directions are streaming M rows in the first form and padded N columns in the
second. Therefore s63 does **not** necessarily lose half a preparation tile.
For K2880/N1152 they cost 13,041 and 25,920 issues. The row-oriented count
is exactly the older 63/M preparation fraction; treating a single-column-tile
preparer as the only physical baseline would be incorrect.

Their RHS programming differs. Row preparation loads a full padded W view;
column preparation loads signs. Packing two independent 63-direction banks
in one column preparation amortizes its work over two actually consumed
visits to the same weight version. It retains a pending 725,760-byte encoded
bank, with a 1,474,560-byte preparation result reservation. These are storage
counts, not a complete live-network capacity or bandwidth proof.

At declared programming price 0.1, the generic baseline gives:

| Preparation scenario | Unweighted issue index | Issue plus program scenario |
|---|---:|---:|
|Fresh row preparation|0.965207|0.983025–0.992139|
|Fresh column preparation|1.025966|1.031827–1.040942|
|Two consumed sealed column banks|0.964825|0.970414–0.979529|
|Only one consumed column-pool bank|1.025966|1.031827–1.040942|
|Two consumed sealed row banks|0.965207|0.976775–0.985889|

The incomplete column pool receives no free amortization for its unused bank.
An unconsumed future bank must not affect earlier values or control choices;
current inputs/candidates may depend on previous consumed banks but not that
future bank. Each bank is consumed at most once per invocation and requires
the same weight version. This is a conditional scheduling scenario, not an
implemented causal-isolation system. Preparation/reuse themselves already
have precedents such as [Slalom](https://arxiv.org/pdf/1806.03287v2); its
secret finite-field integrity theorem is not a real-valued precision theorem.

Programming price 1 erases the baseline margin in all retained preparation
scenarios. Actual RHS rates, transpose staging, scalar norm/control work,
pool storage and energy remain unspecified. The favorable numbers are thus
small opportunities requiring further validation, not a hardware result.

## Scope and next evidence needed

SANA has nine output panels and original M1024, but only one selected16-row
group per invocation has numerical data. The other63 groups are not cloned;
the unweighted mean is not a complete-call workload frequency. ConvNeXt P2
switches these observers off. Full K padding and fixed FP32 returns are paid;
the K256 integer execution mode is still a proposed hardware mode.

The next substantive validation is the generic baseline's actual high/low
kernel and scalar-gate arithmetic, including preparation orientation and
explicit costs. The tested protected branch does not justify a native adjoint
implementation merely to improve on this stronger simple baseline. Broader
consumer-quality and numerical-contract questions remain open.
