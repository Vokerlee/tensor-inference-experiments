# Finite buffer sizing for hardware convolution

The experiment uses the [same fixed convolution issue plans and numerical actions](../2026-12-16-conv-credit-cycle-bound/README.md).
The hardware paths are banked implicit im2col, Winograd with an
external inverse transform, and Winograd with a local inverse
transform. Result capacity and converter queue capacity can each
increase by zero, one, or two input patterns' allocation counts.
The costs are separate resources. Result capacity is measured in
bytes and converter capacity in outstanding commits.

Increasing a circular capacity by one pattern's allocation count
moves its dependency on an older release back by one pattern.
The event endpoints and duration stay fixed. For an original cycle
of weight `W` and pattern delay `D`, the target period `T`
requires `W <= T * (D + n_r * h_r + n_c * h_c)`. Here `h_r`
and `h_c` are the capacity increments in whole patterns.
`n_r` and `n_c` count result and converter dependencies in the cycle.
A violated inequality excludes that capacity pair. Feasible
potentials certify the target in the model with separate link lanes,
subject also to total shared-link work. An earlier feasible pair
dominates any pair with both capacities at least as large in this
relaxation.

The target for each graph is halfway from its original cycle lower
bound down to its aggregate resource work floor. The 45 graphs whose
lower bound already equals the work floor are outside the synthesis
grid. The auditor rebuilt the remaining 1,323 graphs and compared
2,598,894 edges to the predicted dependency shifts. It also checked
all rejected points and verified repeating schedules for the
componentwise minimal feasible allocations. Those schedules use the
actual one-token lending rule on the shared link.

| Hardware path | Graphs below the original bound targeted | Graphs with a feasible relaxed allocation | Graphs with a certified schedule at the target |
| --- | ---: | ---: | ---: |
| Implicit im2col | 56 | 0 | 0 |
| External inverse Winograd | 39 | 39 | 24 |
| Local inverse Winograd | 52 | 24 | 24 |

There are 63 minimal allocations, one per feasible graph in this
grid. Each needs a one-pattern increase to just one capacity.
Of the 126 verified schedules, 115 improve on their original
periods, and 90 meet their target. No checked schedule is slower.
For all 56 targeted im2col graphs and 28 targeted local Winograd
graphs, a cycle independent of both adjustable capacities rules
out the target even with arbitrarily large aligned increases to
these two capacities.

For one positive-filter SANA/4 cohort with local inverse Winograd
and calendar `FFFFR`, increasing result capacity from 10 KiB to
50 KiB lowers the certified period from 555 to 1,460 / 3 model
ticks per four tiles. It meets the target of 491. For one
positive-filter LTX-256 cohort with the external inverse and
`FR`, an equivalent result capacity increase lowers the relaxed
bound to 388, below the target of 404. The certified schedule
still takes 512, down from 528. This case leaves a gap between
the capacity predicted by the relaxed graph and attainment under
the tested arbitration policy.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49783450031)
and [archive index](index.json) preserve the edge shifts, cycle
cuts, potentials and repeating schedules. Capacity increments
are coarse aligned changes in the declared circular allocator.
Unaligned capacities, other schedules, device timing and
physical energy are outside the reported comparison.
