# A retained-value separator explains the Winograd capacity gap

The [compulsory graph-cut test](../2026-12-20-compulsory-graph-cuts/README.md)
proved 12,288 B necessary for paced split Winograd. The
[matched exact archive](../2026-12-20-wan-subframe-last-read/README.md)
finds 12,800 B necessary and sufficient. This comparison checks
whether allocation during a launch, incompatible states at
successive intakes, or retained data across one cut explain
the difference.

## Allocation controls

Replay all original arithmetic, operand readiness, intake times,
feedback and dispatch alternatives under four storage policies.
The physical policy reproduces the archived launch and intake
peaks. In the late-write policy, reserve the new destination
only after a source portion dies in the same dispatch. This
grants shared addressing and a sufficiently large released
slot, with no extra remapping latency. The stable-state control
checks only before and after each action. The intake-only
control ignores capacity during compute. The last two controls
are mathematical relaxations. Separately test selected intake
restrictions and free FP32 feedback at 12 KiB.

## Retained-state bound

For a candidate set of source portions retired at an intake,
collect every required reader and its ancestors. This forces
some graph computations to have started. Compulsory future
inputs and the shared service calendar rule out other
computations by that time. Mark the two sets. Any dependency
path from a forced computation to a future computation crosses
an intermediate value whose producer has started but at
least one reader has yet to consume it. If part of the path
has already executed, the separating value can move to a
later graph edge. It still occupies storage.

Find a minimum-weight vertex separator between the two sets.
Each vertex has the byte cost of its retained value. Replace
each vertex by an input and output joined by a capacity equal
to that cost, and give inter-vertex dependency arcs effectively
infinite capacity. The minimum cut of this auxiliary network
gives a necessary byte count. Shared fan-out counts the same
value once. Distinct operands of a future join can both
contribute to the bound. Compare these costs across all
port-feasible source retirement sets at each intake. This
relaxation does not pick a physical address assignment or require
the selected lower-bound states to form one schedule.

For the transfer control, use the [archived short affine and
convolution graphs](../2026-12-16-live-cut-bounds/README.md).
Separate task start and finish events and give each explicit
stored object its own vertex. The object can be published at
a fixed time, a task's start or its completion, and survives
until every declared reader completes. Only dependencies
with these explicit values carry a storage edge. Compare the
resulting floors with the archived exact optimum at each
feasible deadline.

## Results

Restricting capacity at **only intake 10**, at model tick 2,048,
is enough to exclude 12 KiB, even with no launch allocation
constraint, unlimited capacity at earlier intakes and free
FP32 feedback. Both the stable and late-write variants also
fail. At 12,800 B the original graph finishes in 3,554 ticks.
Transient launch overlap and incompatible earlier intake
choices are therefore unnecessary explanations of this case.

At the critical intake, the retirement set forces the relevant
plane computations to start. The next inverse result still
needs the rest of the input to plane three. The cut requires
512 B for the partial plane and 512 B for the independent
inverse prefix, or equivalent live predecessor values within
the fixed representation. Seven raw portions require 10,752 B
and common staging takes 1,024 B. Together these give the exact
12,800 B lower bound, matching the independently audited
schedule. The previous cut bound already gave the exact
4,096 B for split direct convolution at the same port and
arrival settings. Whole-frame Winograd remains at a 14,848 B
bound against its 15,872 B exact minimum. The new rule
therefore supplies a stronger necessary test, with room for
other resource and history constraints in some layouts.

On 352 feasible deadlines in the independent short-graph
archive, the separator exceeds the existing bound in 113
cases and never exceeds the exact optimum. Combining the
bounds raises exact matches from 30 to 64. The delay-sensitive
affine graphs contribute 104 improvements and the Winograd
fragments nine. The im2col fragments already match their exact
optima in all 15 feasible cases. This transfer covers graphs
with different object publication and read rules. It remains
a finite calendar audit. No device performance is measured.

For hardware design, a launch-overwrite capability alone
cannot recover the missing 512 B at this Winograd cut. Reducing
capacity requires a different graph or representation, or a
different availability contract. One remaining option is to
carry a sufficient combined state for the late subtraction.
That changes the numerical recurrence and requires a separate
receiver-accuracy and service comparison.

## Reproduction

Run `python3 scripts/compare_wan_launch_liveness.py --output /tmp/wan-launch-liveness.json`.
The [allocation replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50582426281),
[isolated intake replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50582539881),
[separator replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50582625122)
and [explicit-object transfer](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50582772264)
produce matching results on their shared checks. The final run
produced [result.json](result.json) from
`snapshot/wan-launch-liveness-20261220`.
