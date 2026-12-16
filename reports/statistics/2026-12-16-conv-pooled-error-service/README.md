# Certified error pooling changes timed convolution choices

This replay combines archived [ReLU certificates for convolution
prefixes](../2026-12-16-conv-shared-spatial-residual) with the
[ordered result-lifetime model](../2026-12-16-conv-result-release-granularity).
It uses the same captured SANA/LTX spatial slices and declared
synthetic filters. A tile chooses a fixed-order INT8 rounding
prefix on hardware implicit im2col or Winograd F(2,3). Exact reference
outputs match across paths. For each tested bound level, the menu
takes the longest eligible prefix, deduplicates it, and retains the
all-wide prefix. This is a fixed finite menu, not an optimal
subset search over all possible masks.

The receiving contract is a weighted aggregate of tiles after
ReLU, normalized by each tile's reference amplitude. Each tile has
a certified absolute infinity-norm error divided by its amplitude.
The weighted sum of these bounds certifies the normalized aggregate
without requiring signed cancellation. Each action also has a
common hard per-tile cap of 1/32. The three experiments require
a bound of 1/64 on each tile, each weighted prefix of the aggregate,
or the final weighted aggregate, respectively. They use readout
weights (1,1,1,1), (1,1,2,4) and (4,2,1,1) as declared sensitivity
controls. An earlier reader or a different norm could have its own
stricter admission contract.

The timed comparison uses two input slots of 16 KiB, an 11,264-byte
result budget, two archived service regimes, and whole-result or
refined result lifetimes. im2col retention is recomputed for the
new prefixes under the same 16 KiB input budget. The matrix uses
the same conditional issue geometry and both paths keep the same
external receiving function. The search optimizes mode and
precision prefix together in the fixed tile order.

## Results

Each result layout has 96 readout settings. The counts compare
exact final receiver completion times in the finite menu.

| Result layout | Prefix improves local | Pooled improves local | Pooled improves prefix | Local and pooled have disjoint winning families |
| --- | ---: | ---: | ---: | ---: |
| Whole result | 67 | 91 | 52 | 0 |
| Refined lifetimes | 67 | 90 | 52 | 6 |

The six winner changes are all from uniform Winograd to a mixed
im2col and Winograd sequence. They occur in two positive-filter
SANA cohorts under the slower conversion regime, for each of the
three weighting patterns. For example, with equal weights in a
SANA/4 cohort, local admission gives 388 slots for Winograd and
394 for the best mixed schedule. Pooling yields 380 and 378.
The larger bound on one tile can be paid by tighter bounds on
others, opening a schedule with different converter, matrix and
result-release demands.

In a positive SANA/8 case with weights (1,1,2,4) and the fast
service profile, refined lifetimes give optimum times 324, 314
and 285 slots under the local, prefix and total contracts. The
pooled optimum retains the last tile exactly and spends more than
1/64 on the first tile. Its final weighted bound stays within
1/64. This is not a valid schedule for a prefix reader requiring
that same bound at the first tile.

The independent checker reconstructs each numerical menu from
the frozen bounds with explicit unit conversion, then evaluates
161,460 admissible sequences using a separate precedence graph
and capacity replay. Longer prefixes that need higher accumulated
error are excluded under each relevant contract. No task-level
accuracy, observer latency, physical hardware time or energy
estimate follows from this controlled readout. The exact
reference amplitudes and weights are supplied to the offline
search.

The initial hosted audit stopped because a local name shadowed
the archive-checking function. The [successful hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49748862810)
uses the corrected audit. The [verification record](index.json)
binds the frozen sources and retained results.
