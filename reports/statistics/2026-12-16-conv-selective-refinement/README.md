# Selective convolution observers with an optimistic screen

Use the [previous preactivation-information experiment](../2026-12-16-conv-relu-information)
with the same finite INT8 implicit im2col and Winograd menus,
two readouts and two producer service rates. The SANA and LTX
activation captures, synthetic filters, ReLUs, exact final
normalization and modeled 8-slot price for a two-lane moment
observer are the same. This experiment permits selecting which
of four tiles pay that price.

For each 32-lane source group, the coarse positive and negative
masses are sums of the unknown two-lane masses. The maximum
of the child coefficient lower endpoints and minimum of their
upper endpoints bound the future two-lane support optimistically.
They give an upper bound on the refined lower endpoint and a
lower bound on the refined upper endpoint. These are directed
bounds and may cross. They propagate as optimistic signed error
endpoint constraints through the same linear join and ReLU.
An optimistic pass alone never permits execution. An optimistic
failure means that the finer source statistics cannot certify
that action in the stated envelope.

From the common four-tile coarse preview, find the fastest
optimistically admitted sequence and observer subset with the
modeled cost included. If it cannot beat the coarse optimum,
skip acquisition. Otherwise either pay for that subset or
require a further guard. The guard admits an observer subset
only if a sequence still certified by coarse bounds finishes
at the coarse optimum with that subset's cost applied. After
acquisition choose the best actually certified sequence paying
the same sunk cost. Compare against an oracle that knows the
results of every candidate fine observation for free, then
pays only for the chosen subset. That oracle bounds the value
of subset selection in this model.

The experiment charges observation delay on the selected tiles
after their raw inputs are ready and before path-dependent
service. A complete four-tile coarse preview, the numerical
certificate work, actual acquisition and storage hardware, and
the common vector readout require separate accounting.

## Results

The timing outcomes below apply separately to each of the two
readouts across its 32 settings. Every policy is compared to
the fastest coarse-certified schedule with no observer charge.

| Policy | Faster | Slower | Same |
| --- | ---: | ---: | ---: |
| Observe every tile | 6 | 26 | 0 |
| Choose the subset with knowledge of all fine outcomes | 6 | 0 | 26 |
| Optimistic screen and paid fallback | 6 | 1 | 25 |
| Optimistic screen with baseline-preserving fallback | 4 | 0 | 28 |

The coarse screen rules out all profitable subsets in 10 of
the 32 settings per readout. It leaves 16 false positives
where the fine-subset oracle has no opportunity. Across all
settings the certified guarded rule observes 44 tiles for the
sum and 50 for the contrast, compared with 128 for the always-on
observer and 10 for the fine-subset oracle. The guarded rule
only prevents the modeled time increase. It can still spend
work on refinements that do not improve time.

The oracle for subset choice never beats the better of the
coarse and always-on alternatives in time. It does reach that
optimum with fewer observed tiles. For a positive SANA/4
case, the coarse schedule takes 346 model slots. Always-on
observation takes 295, and the same optimum is possible by
observing two of the four tiles. The guarded policy takes
316 slots with three observations. In the slow unguarded case,
positive-filter SANA/8 rises from 346 to 354 after an optimistic
candidate is rejected using paid results. The guarded policy
uses a different subset and retains 346.

An independent checker validates 121,500 finite directed
endpoint controls, reproduces 85,698 join/sequence cases and
evaluates 211,708 schedules with a separate dependency graph.
The first two hosted snapshots used ordinary corner extrema
in the checker on a directed reference pair. Such a pair
can be inverted. The [verified run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49755696634)
uses the sign-specific scalar endpoint law and verifies it
over the finite controls. The [archive index](index.json)
binds the source, complete audit and original job log.

Timing and observation counts are modeled. The exact final
readout scale and coarse preview are supplied, and the
computational cost of searching for a subset, as well as a
physical implementation of the observer, is outside the replay.
