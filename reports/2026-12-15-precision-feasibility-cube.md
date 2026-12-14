# Fixed-receiver precision patterns with unchanged source statistics

The first frozen gate passed all 134 patterns in seven configurations,
1,600 complete rounding/precision profiles, 666 early/late query pairs,
134 compatibility subfamilies, 24 unseen-block witnesses and eight damaged
units. In the largest configuration, all 64 feasibility patterns of six
precision modes occur under one fixed matrix and one common source histogram.
This verifies a finite construction, not its occurrence in trained networks,
a general proof, scientific priority or an accelerator energy advantage.

## What the construction distinguishes

Each configuration fixes one receiving row, uses BF16-representable source
values and weights, pads to 128 inputs, and replicates the row to produce
128 FP32 outputs. Only the positions of selected source values change.
The ordinary configurations use one through six precision modes, starting
at two significant bits. A separate three-mode instance uses precisions
`3,4,5` and weights compatible with signed INT4 codes `0,+/-1,+/-2,+/-4`
under one common scale. This is representability, not native execution of
all these modes on the current array.

For every configuration, all source patterns have the same complete source
histogram, per-mode quantization-error histogram and source squared error.
Their ordered coarsest reconstructions are also identical. Nevertheless,
the receiving squared errors produce every possible combination of accepted
and rejected catalog modes at the declared budget. A full histogram is
therefore insufficient for the budget query on this family, even when both
candidate source error norms are supplied exactly.

Nearest-even rounding and truncation toward zero are evaluated separately;
they agree on this family's values. A relative output-error flag also
reproduces each pattern, with the comparison defined without division when
the reference is zero. The separate INT4-compatible instance includes a
nonzero-reference `1,0,1` error-flag pattern. It is not a reproduction of
failure on any published workload.

## Finite-word control and query information

The evidence preserves every source, weight and reconstructed BF16 word,
all 128-word output vectors, all source-error histograms/losses and the
binary32 product plus forward/reverse accumulation traces. The auditor
checks exact representability and rebuilds the IEEE words independently.
The general any-reduction-order argument remains hand-derived; this gate
executes and verifies only the two declared orders. It establishes no
contract for a non-IEEE native reduction unit.

The source-derived parity encoder retains one bit per candidate mode and
answers all late mode queries. All retained states are distinct. If a mode
query is known before acquisition, a one-bit suffix accumulator answers it
on this restricted family. The gate checks every early/late answer against
actual receiving losses, not only generator labels. One-bit answer size
does not mean one-bit acquisition work; static schedule and physical reads
remain additional costs. This encoder is not a general neural controller.

The seven configurations also contain complete joint-compatibility controls.
For each singleton-bad source, every other mode is feasible. Every proper
subfamily shares a cheap feasible mode, whereas the complete family shares
none. For three or more modes this distinguishes pairwise compatibility
from joint compatibility. The always-safe exact-operand fallback is excluded
by a declared cost cap for this claim; admitting it makes every family
compatible. Hypergraph compatibility and functional coding are prior ideas.

For each source block, an alternate source matches every other block but
changes whether any cheap mode is feasible. These 24 retained witnesses
support the hand-derived block-query adversary argument. They do not
enumerate all query algorithms or prove a hardware-cycle lower bound.
Always selecting a safe fallback needs no query; the argument concerns
exact optimality or certifying that no cheap mode is feasible.

## Frozen scope and independent verification

The fixed corpus consists of every binary pattern for catalogs `(2)`,
`(2,3)`, ..., `(2,3,4,5,6,7)`, plus every pattern for `(3,4,5)`.
Both rounding rules include the exact-operand eight-bit fallback. Complete
records are retained in configuration/mask/rule/precision order.

The producer uses exact fractions and struct-based binary32 operations.
The auditor imports no producer code: it decodes BF16 into integer units,
rounds by integer arithmetic, multiplies directly and constructs IEEE words
without floating-point conversion. It verifies all source statistics,
output traces, query states, compatibility intersections and alternate
sources. Eight preserved damages test pattern omission, fixed weights,
source histogram, coarsest codes, truncation output, late state,
compatibility intersection and the reference FP32 trace.

All three source files were frozen before the first hosted push at
`52695eeb1f75649427b5655c2b02977ed4101ccb`, tagged
`research/precision-feasibility-cube-source-20261215`. Protocol SHA-256:
`164194d911af1697aa4274289fb48e57c4c81940b99826398e9d53097f94c309`.
[Run 49415767971](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49415767971)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-precision-feasibility-cube)
preserves all five ZIP members, the full hosted log and source/member-bound
manifest. The 108,988-byte capsule preserves 6,866,275 raw bytes. SHA-256:
`ce0053aa6b0a70b2bd539a04396f4424739340ccc9cf0852f2a387c51c4426d7`.
No raw duplicate was retained.

Producer/auditor CPU user times were 3.41/0.55 seconds, wall times 3.64/0.59
seconds and peak RSS 41,992/49,992 KiB. These are different verification
tasks, not a speed comparison or target times. Pinned Python 3.12.16/stdlib
ran on standard hosted CPU with limits of 180 CPU seconds, 210 wall seconds
and 512 MiB virtual memory per process, plus a ten-minute job limit.
No models, additional packages, caches, artifacts, paid hardware or local
numerical execution were used.

The result motivates studying query-specific observation and acquisition
costs beyond global source statistics. It does not show that every useful
controller needs complete data, or that its restricted parity construction
provides a practical optimization for general networks. Source promises,
receiver geometry, error contracts, fallback costs and acquisition timing
must accompany any transfer.
