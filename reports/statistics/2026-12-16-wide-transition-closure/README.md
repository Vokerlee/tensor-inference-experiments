# Incremental closure of wide hardware transitions

The [wide suffix compiler](../2026-12-16-wide-suffix-transfer)
prunes redundant complete continuation functions after
enumerating all wide paths. This experiment extends the
compiler to partial continuations. A state transfer maps
the original boundary clocks to the new clocks, ordered
input releases and output storage credit. Output credit
is represented as a readiness function on the legal
allocation demands of the fixed service model. Its grid
has 22 positive steps of 512 bytes for 11,264 bytes of
result capacity. Other byte granularities or resource
orderings require a different model.

A one-tile wide transfer is composed with the current
partial transfer by substituting every boundary-clock
and credit expression. Each output is a maximum of a
finite set of scalar boundary terms plus offsets. The
compiler retains a partial transfer unless another
candidate uniformly covers **every** output coordinate.
A dominated transfer can be discarded before expanding
further tiles because the next fixed wide action is
monotone in all these clocks and credit times. Pending
conversion is carried as its last commit. This is
sufficient for wide continuations with no new conversion,
and does not summarize arbitrary later narrow work.

The experiment keeps the same ordered hardware
im2col / Winograd paths and standalone GEMM fixture,
two service profiles, and reached boundary states
from the prior streamed receiver replay. It tests a
24-tile compilation target with explicit frontier and
comparison caps. Scalar prefix completion and complete
state dominance are evaluated separately.

## Results

| Wide service profile | Deepest completed layer | Generated states across completed layers | Retained full transitions at deepest layer | Completion-only functions at deepest layer |
| --- | ---: | ---: | ---: | ---: |
| Convolution, profile (1,1,4,2,8,12) | 17 | 1,877 | 169 | 19 |
| Convolution, profile (8,2,2,2,32,24) | 16 | 1,777 | 166 | 18 |
| Standalone GEMM, either profile | 24 | 25 | 1 | 1 |

The convolution profiles stopped while attempting the next
depth because the comparison cap of 220,000 was reached.
The completed 17- and 16-tile depths correspond to 131,072
and 65,536 possible full convolution mode sequences before
pruning. The generated-state count in the table sums all
complete compiled layers, including the empty root. The
GEMM control has one wide mode and does not branch. At depth
eight the complete convolution boundaries still retain
43 and 50 transitions, respectively. If the remaining
quantity of interest is only the present completion time,
each of these projects to ten nondominated formulas. That
more aggressive last-step comparison is invalid for pruning
intermediate transition states.

The independent checker found an explicit scalar reversal
in profile (1,1,4,2,8,12), from an empty boundary. The prefix
Winograd → im2col finishes at 235 model slots, while
im2col → Winograd finishes at 242. Append the same all-wide
im2col tile to each and the final times become 379 and 371.
Keeping just the earlier scalar prefix would discard the
better full witness in this pair. This ordering depends on
the fixed stage and capacity model.

The checker builds direct symbolic prefix transitions
without composing the compact state maps. It verifies
1,493 elimination certificates and their retained witness
chains. It compares with numeric exhaustive evaluation for
160 horizon/boundary combinations through nine tiles,
and verifies 1,348 retained plan executions at the final
completed depths. The first run failed to write the
counterexample because the clock seed constant was missing
from the witness-output script. The [corrected hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49760316402)
completed the model and independent audit. The [archive index](index.json)
binds the retained evidence and frozen sources.

The result gives an exact compiler within the declared
fixed-order wide service model and bounded tested horizon.
It establishes neither polynomial frontier size nor the
physical controller's latency, memory bandwidth or energy.
