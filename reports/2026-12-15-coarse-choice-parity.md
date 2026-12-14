# Joint coarse choices and parity: first independent gate

The first hosted gate passed for 1,521,336 joint coarse reconstructions over
362,880 source/receiver cases, 114,630 admissible residual pairs and 486
integer-minimum records. It verified 39 common witnesses, nine expected
outside-contract counterexamples and eight damaged units. This is finite
verification of a candidate mathematical contract, not a general proof,
scientific-priority claim, runtime optimization or hardware-energy result.

## What the contract asks

A source has `b` significant bits in the binary binade `[1,2)`. Fine precision
is `p`, coarse precision is `q<p`, and `3<=p<=b-1`. Fine rounding is nearest
even, with fixed scale, covering endpoints and no clipping or flush to zero.
For each source coordinate, the coarse menu contains its two surrounding
coarse codes; an already representable coordinate remains unchanged. The
oracle may choose these codes jointly, using the receiving matrix `V`.

With `G=transpose(V)*V` and `h=2^(b-p-1)`, the candidate criterion is

`G[i,i] >= h * sum(abs(G[i,j]) for j != i)` for every row `i`.

Under the stated contract, this is proposed as the exact condition for fine
rounding to have no larger receiving squared error for every allowed source
than any coordinated coarse choice. Errors are measured against `V*x` in
exact decoded-value arithmetic. General sufficiency and necessity remain
hand-derived; this gate checks the explicitly finite corpus below.

The producer retains every fine loss and every joint coarse loss, not only
minimum losses or selected examples. The auditor independently reconstructs
the entire oracle and its first minimizers. For each failing Gram row, one
source witness is also checked against every nearest-even coarse precision
from `2` through `p-1`. The same witness works for that whole menu in all
39 checked constructions. This is stronger evidence than comparing just
one pair of precisions; it is not verification of every possible matrix.

## Why parity and admissible codes matter

In source-grid units, write fine residual `r`, coarse residual `s=r+2*h*k`.
Nearest-even rounding implies `abs(r)<=h`; odd `k` additionally requires
`abs(r)<=h-1`. The pair certificate being checked is

`h * ((s1*s1-r1*r1)+(s2*s2-r2*r2)) >= 2*abs(s1*s2-r1*r2)`.

The parity restriction excludes a false endpoint combination. Six retained
counterexamples remove that restriction and violate the pair certificate.
Three further controls change the fine tie rule, admit a distant floating
code outside the local coarse lattice, or allow an inactive coordinate to
carry a correction. Each violates the corresponding broader guarantee.
These are expected scope boundaries, not in-contract failures. In particular,
a result about adjacent coarse codes does not cover an arbitrary floating
codebook, and a sparse-support result cannot silently allow new nonzero codes
outside that support.

## Frozen coverage and independent controls

Phase checks use `h` in `{1,2,3,4,8,16}`, shifts from `-4` through `4` and
all admitted integer residuals. The value `h=3` tests the abstract lemma,
not a binary-format parameter. All 114,630 ordered state pairs are retained.
For 486 `(h,a,b)` triples, the proposed endpoint minimum and its parity
correction are checked by minimizing the direct signed-square expression
over every admitted residual pair. No general integer proof is mechanized.

The eight `(b,p,q)` triples are `(4,3,2),(5,4,3),(5,4,2),(6,4,3),`
`(6,4,2),(8,4,3),(8,4,2),(8,3,2)`. All use two inputs; those with `b<=5`
also use three. The resulting 11 rows each have six receivers, covering
identity, rank deficiency, signed/equality or interaction boundaries,
a violation and an orthogonal control. Every source tuple is included.

The producer uses explicit codebooks and Gram quadratic forms. The auditor
imports no producer code: it rounds by integer quotient/remainder, measures
errors by direct products with `V`, and independently enumerates coarse
choices and phase minima. Eight damaged units target the fine tie rule,
parity membership, phase gap, minimum identity, missing coarse choice,
oracle loss, common witness and counterexample label. All were rejected.

## Provenance and resources

The three source files were frozen before the first hosted push at
`456df656da85c5f3ec20ea500ec797dd3e24bf01`, tagged
`research/coarse-choice-parity-source-20261215`. Protocol SHA-256:
`8fac91bb7882428da8e34237f3d4c4fdfda366ad30e27813a725ca6bf3a79450`.
[Run 49405195920](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49405195920)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-coarse-choice-parity) preserves
the full hosted log, source/member-bound manifest and all eight ZIP members.
The 2,030,436-byte capsule contains 14,030,364 raw bytes. SHA-256:
`eceaf05c4a2c06e647f2a6d92f98417ef825e447a208e9262dfacd2f692807f3`.
No separate raw duplicate was retained.

Producer/auditor CPU user times were 3.64/7.89 seconds, wall times 3.74/7.93
seconds and peak RSS 61,680/66,804 KiB. These are different verification
tasks, not target times or a speed comparison. Pinned Python 3.12.16/stdlib
ran on bounded standard hosted CPU: 180 CPU seconds, 210 wall seconds and
512 MiB virtual memory per process, with a ten-minute job limit. No models,
packages, caches, artifact uploads or local numerical execution were used.

## What remains open

Receiver-aware lattice quantization and GPTQ/Babai geometry are prior work.
Changing weights to activations alone does not establish a contribution.
The current question instead concerns universal quality ordering under a
fully stated source, rounding and admissible-code contract. A useful general
apparatus must explain which changes to that contract change the order,
what can be certified cheaply, and when stronger observation is necessary.
Preparing receiver information, composition across a network, native
arithmetic, observation cost and task accuracy remain separate obligations.
No energy advantage or cheap runtime implementation follows from this gate.
