# Sparse support and mixed binades: first independent precision-order gate

The first hosted gate passed for 24 parameter rows, 144 receivers and all
1,852,224 retained source-tuple contrasts. The auditor also verified 1,464
fixed support/binade fibres, 152 constructed witnesses and eight damaged
units. It found no mismatch for the adjacent-precision condition H1 or the
exploratory non-adjacent condition H2. These are finite checks, not a proof
for every matrix, a scientific-priority claim or a target energy result.

## The claims and their scope

Sources have `b` significant bits. Nonzero values occupy one or two normal
binary binades, with zero also permitted. Fine precision is `p`; coarse
precision is `q`. Both use nearest-even rounding with covering endpoints,
fixed scale, no clipping and no flush-to-zero. The same receiving matrix
`V` defines exact decoded-value squared errors relative to `V*x`.

Write `G=transpose(V)*V`, `h=2^(b-p-1)`, and let `D` be the allowed binade
span. For inputs with at most `s` nonzero coordinates, the candidate exact
universal ordering criterion is

`G[i,i] >= h * 2^D * T_i(s-1)` for every row `i`,

where `T_i(s-1)` sums the largest `s-1` absolute off-diagonal entries in that
Gram row. At `s=1` the sum is zero. For a known support and known coordinate
binades, the checker uses their actual cross terms and exponent ratios.
It does not replace them with independently selected marginal worst cases.

H1 fixes `q=p-1`. H2 asks whether the same condition also holds for `q=2`
when `p>3`. The protocol allowed H2 to be falsified without treating a
preserved counterexample as an audit failure. No such mismatch occurred
in this corpus. The result supports further analysis of the coarse gap;
it does not validate arbitrary coarse encodings or a general H2 proof.

## What the examples distinguish

A same-binade rank-deficient receiver can preserve refinement near the
source precision. Allowing different source binades can remove that property.
For `b=5,p=4,q=3`, the receiver `[1,1]` and source `(11/8,25/8)` give fine
error `1/64` and coarse error zero. Both source values are BF16-representable.
Their different binades matter even though the quantizers and receiver are
fixed. This tuple is in the complete two-binade corpus.

Sparsity changes the interaction set. The declared three-input chain supplies
cases where every at-most-two-nonzero input preserves the order while a
three-nonzero source violates it. Counting active coordinates and treating
all receiver cross terms as simultaneously relevant are different contracts.
This is not a measured prevalence claim for trained networks.

## Frozen corpus and independent control

The fixed `(b,p)` pairs are `(4,3),(5,3),(5,4),(6,4),(8,4)`. Each uses the
unique coarse menu `{p-1,2}`, spans `D=0/1`, and two-input receivers; pairs
with `b<=5` also use three-input receivers. Each scalar alphabet contains
zero and every declared finite source value. Every Cartesian tuple is
retained through its lexicographic contrast profile.

Six receivers per row cover identity, rank deficiency, signed/equality or
support-sensitive boundaries, a violation and an orthogonal control. Complete
scalar rounding tables, count minima/argmins, fixed-fibre minima/argmins,
criteria, labels and every failing-row attainer are preserved. No random
selection or after-result source tuning was used.

The producer enumerates codebooks and evaluates Gram quadratic forms. The
auditor imports no producer code: it rounds by quotient/remainder on the
actual binade and multiplies errors directly through `V`. Integer dyadic
units avoid additional host rounding. Eight corruptions target zero coverage,
known binades, sparse prefixes, exponent penalty, coarse precision, profile,
attainer and receiver coverage.

## Provenance and resource limits

All three source files were frozen before the first hosted push at
`328c67ee7ccab80d7debdc6dc49000ce8bbf109d`, tagged
`research/sparse-binade-order-source-20261215`. Protocol SHA-256:
`7e7fd22bba35abb044a9132ea15f48d2a5cbecca7825cb3396f1e764ffe53d24`.
[Run 49400706559](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49400706559)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-sparse-binade-order) contains
the full hosted log, source/member-bound manifest and complete six-member ZIP.
The capsule has 583,093 bytes and preserves 7,437,578 raw bytes, including
all contrasts, the empty mismatch list and all damaged units. SHA-256:
`89bba37d0cf741e58389c5174e26e2b46109c6d27aa51b127c0dbf53f79dc512`.

Producer/auditor CPU user times were 7.49/13.61 seconds, wall times 7.54/13.64
seconds and peak RSS 39,736/39,400 KiB. These are different verification
tasks, not target times or a speedup comparison. The gate used pinned Python
3.12.16/stdlib on bounded standard hosted CPU, without models, packages,
caches or artifact uploads. No local numerical execution occurred.

The inspected cumulative-coherence literature already supplies support-sensitive
correlation profiles; independent-noise precision bounds address another
question. A possible contribution needs a sharp numerical contract and useful
consequences beyond those existing tools. Gram/profile preparation, observation
cost, actual input dependencies, native arithmetic and task accuracy remain
separate obligations. No new runtime optimization or native low-bit mode is
established by these mathematical profiles.
