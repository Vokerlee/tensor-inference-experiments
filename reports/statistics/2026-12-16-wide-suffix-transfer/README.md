# Compiled wide continuation time with raw clocks and result storage credits

The [streamed receiver policy](../2026-12-16-streamed-receiver-admission)
uses the fastest wide completion from the current service state
as its timing reserve. This comparison replaces recursive service
replay for that query with an exact compiled boundary function.
Its input includes source, preparation, matrix, link and vector
clocks, recent input release clocks, the last pending conversion
commit, and a set of ordered capacity-release queries for output
storage. No future activation values or candidate precision
observations are required. The result is a time projection
for the same declared action menu, not a new quality rule.

For each fixed wide suffix the compiler propagates the maximum
of boundary clocks plus constant offsets. To evaluate an output
reservation, it walks the newly introduced future records in
last-to-first order. If those records exhaust the capacity, a
specific future release gates the stage. Otherwise it emits a
query against the previous record history at the remaining
request size, including the sum of those future allocations.
This allows the same compiled expression to be evaluated on
different im2col and Winograd boundary states with different
old result-memory record sizes. Wide stages issue no new
rounding conversions. They still depend on the last already
pending conversion commit.

A sufficient dominance test removes one continuation if another
has no greater completion on every modeled boundary. A term is
covered by a term with a greater offset measuring the same clock,
a later ordered input release, or at least as large a storage
credit demand. The finite minimum of the surviving expressions
therefore gives the original optimal wide completion.

## Results

The convolution suffix has a wide im2col and a wide Winograd
option per tile. The same counts were observed under both
declared service rates.

| Remaining convolution tiles | Enumerated sequences | Retained functions | Terms across retained functions |
| --- | ---: | ---: | ---: |
| 1 | 2 | 2 | 18 |
| 2 | 4 | 4 | 47 |
| 3 | 8 | 5 | 67 |
| 4 | 16 | 6 | 91 |
| 6 | 64 | 8 | 149 |
| 8 | 256 | 10 | 209 |

At length eight, the 209 terms require 22 distinct old
storage-credit queries shared across the ten functions.
The standalone GEMM fixture has one wide path, so there is
no reduction in alternative counts. Its length-eight compiled
expression has 29 clock or credit terms and 22 distinct old
credit queries. These are counts of retained expressions and
state queries. They do not give a measured implementation
speedup. Current compilation still enumerates all wide paths.
Each physical credit lookup and the minimum/maximum reductions
need a hardware, compiler or runtime cost assessment.

Across the archived streamed traces, the independent replay
checks all candidate time projections for the current tile at
the trace's declared observation charge, including candidates
that the precision policy rejects. This covers 6,064 convolution
and 5,120 GEMM queries. For convolution the cumulative number of
candidate suffix alternatives considered falls from 24,048 to
18,912. All projections match the wide completion found by a
separate scalar resource graph. The additional audit compares
896 individual retained functions on independent boundary
states. Eight length-eight frontier checks cover both producers,
both service profiles and both an empty and a reached boundary.
They match numeric enumeration, including the 256 convolution
paths in each such check.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49759079060)
and [archive index](index.json) retain the source and replay.
The online term counts exclude the cost of enumeration during
compilation, coefficient or deadline metadata transfer, and
the implementation of variable-sized output lifetimes. No
hardware timing or energy measurements were made here.
