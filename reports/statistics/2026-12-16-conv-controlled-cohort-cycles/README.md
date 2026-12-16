# Controlled service cycles on repeating convolution workloads

The [fixed periodic comparison](../2026-12-16-conv-periodic-mode-optimum)
optimized one four-tile sequence repeated unchanged. Here any
of its four frozen, receiver-certified alternatives may be
selected each time a workload phase is visited: independent,
shared or joint im2col, or Winograd F(2,3). Preserve the same
16 cohorts, 256 resource settings, finite source and result
capacity, converter credits, and ordered warm service model.

A state contains the next workload phase and live relative
timing state. Timing constraints older than the most recent
source acquisition can be clamped to that clock. Expired
result reservations can be removed. Rematerializing this
relative state at an arbitrary clock origin must generate
the same transition offsets as the original absolute state.
All actions are taken from the frozen numeric comparison.

The graph contains every reachable state and every legal
action transition. Each edge advances exactly one tile and
has weight equal to the acquisition-clock increment. For a
closed finite graph, the minimum reachable cycle mean is
the best achievable asymptotic time per tile. The producer
uses [Karp's algorithm](https://doi.org/10.1016/0012-365X(78)90011-0)
on the strongly connected components to find a mean. A
matching cycle and feasible reweighting potentials certify
optimality. The independent verifier reconstructs every
one-tile transition using the stage precedence graph,
checks reachability and closure, then checks the potentials
and cycle without rerunning Karp's calculation.

## Results

All 256 state graphs close. Together they contain 10,140
reachable states and 40,560 action transitions. The largest
instance contains 119 states. No capacity-limit stop is
needed. The optimal mean equals that of the best
fixed four-tile sequence in all 256 settings. A matching
four-edge cycle is extracted in each setting. This does
not exclude other cycles of equal mean.

Allowing the mode sequence to change between passes
therefore provides no extra steady-state speed in this
particular pipeline and candidate family. The result
does not extend to different source reuse, additional
precision or placement options, reordering inside a tile,
unfrozen weights, or cross-tile numerical coupling.
It also does not determine the lowest resource work among
cycles tied on throughput. Physical timing, energy and
policy sensing costs are outside the model.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49734210741)
retains the reachable graphs, cycle witnesses, potentials and
independent verification. The [archive index](index.json)
pins the frozen source, previous fixed optima and original log.
