# Exact return partitions with finite source lifetimes

The [reduction width study](../2026-12-17-dyadic-reduction-exactness)
determines the minimum significand width for exact reassociation of a
list of dyadic addends. This study uses the test in both stages of a
return program. Source atoms are exact matrix partials or signed
contributions to the receiving vector. Contiguous groups are summed
locally, returned once per group, and summed again at the receiver.
Groups sharing a return use the same cuts for all their lanes.

A local group starts only after all its source atoms are available
and before any of their leases expires. Exact local addition runs
in one serialized stage and can overlap the previous transfer.
One return slot paces the local commits. Each group consumes a
base tick plus a tick per extra addend in the main profile. The
return occupies two declared ticks there. Width means significand
width. It does not imply a matching narrow transport format or
measured hardware latency.

## The exact search and its causal limit

A history is described by the last commit and return, count of
returns, and the per-lane summary of emitted subtotals. Histories
with the same summary and stream position have the same arithmetic
continuations. Earlier times and fewer completed returns suffice
for dominance. If the emitted prefix plus the whole remaining exact
sum fails a precision check, no future partition can fix it.
If the prefix plus every remaining individual atom is exact under
arbitrary association, the precision state for that lane can be
discarded. A timing-only lower frontier whose points have exact
witnesses closes the search immediately. Bounded searches preserve
the distinction between a witnessed point and an unresolved search.

At three bits of outer precision, take the initial atoms
$(-12,-12)$ arriving at tick zero. The first expires at tick two,
before either suffix atom arrives at tick three. With local width
six, groups of length at most two and final deadline nine, the
two continuations give different forced first cuts.

| Remaining values | Required exclusive stops | Returned values | Final tick |
| --- | --- | --- | ---: |
| $(-17,-7)$ | $(2,4)$ | $(-24,-24)$ | 7 |
| $(12,7)$ | $(1,3,4)$ | $(-12,0,7)$ | 9 |

The index positions in this table count atoms consumed. A policy
that sees only the initial atoms cannot choose a first cut guaranteed
to work in both continuations. Extra retention, a sufficiently
wider format, or a distinguishable producer message can change
this information constraint.

## Screening an unreleased total

For any positive precision threshold at which exact numbers must be
multiples of $2^j$, let $P$ and $-N$ be the extreme prefix subset
sums and let $d_j$ be the least magnitude addend nonzero modulo
$2^j$. The largest prefix subset sum with residue different from
$P$ is $P-d_j$. The corresponding smallest one with a residue
different from $-N$ is $-N+d_j$. These extrema determine when an
unknown suffix total must satisfy a congruence and when it is
impossible irrespective of its residue. The intersection with a
producer range is a finite collection of intervals with binary
congruences. We test that descriptor against explicit subset sums,
including signed values and nonzero residues.

A symmetric range and a homogeneous lattice always permit a zero
suffix. They cannot exclude a numerically exact prefix by themselves.
A signed range that excludes zero or a nonzero phase bit can supply
different information. One low-bit phase of a scaled signed product
sum is computable by an AND and parity reduction on packed bitplanes
of its integer activation and weight codes. The experiment checks
that phase against the exact product sums, and keeps its metadata
cost separate. The suffix check proves incompatibility when it
rejects. It does not grant credit for the actual future block
service or for a particular partition.

## Captured precision and timing contrasts

For matched SANA fragments with E4M3FN activations and fixed
route-specific W8 coefficients, the main profile uses 32 local
and 24 outer significand bits. Exact return partitions exist for
185 of 192 im2col local output coordinates and 148 of 192 Winograd
coordinates. Shorter source retention leaves 185 and 141. The atom
sequences are route-specific and both end at the same named
linear receiver. SANA retains partial channel fragments, so
these counts do not measure N128 utilization.

At the diagnostic horizontal difference with a stricter 16-bit
outer precision, exact Winograd return partitions exist for 34 of
96 coordinates. The longest-local policy reaches 23. The policy
that launches as soon as the first remaining atom is available
reaches 17, and allowing two ticks of observation reaches 29.
The fixed wait also misses deadlines in other profiles. The
declared model has a complete finite lifetime and timing budget,
with no speculative restart or alternate-precision launch counted
as a successful schedule.

The Wan temporal controls retain full receiving panels with
diagnostic atoms distinct from the original native array issue
order. Prefixes that survive a bounded search carry witnessed
completions only. A case that reaches the search cap may still
contain undiscovered points. These are service results for exact
decoded partials, with no silicon energy, speed or generated
output quality extrapolation.

## What the extra phase bit resolves

Across 13,356 comparisons, the source range and its homogeneous
lattice do not change any decision. The low-bit phase does rule out
some prospective launches that leave no compatible exact suffix
total. The table counts modeled returns issued by the policy on
traces where it subsequently fails to complete. These counts do
not charge the parity lookup or price successful output latency.

| Fixed lookahead wait | Range and lattice | With phase | Candidate prefixes rejected with phase |
| --- | ---: | ---: | ---: |
| 0 ticks | 7,732 | 6,797 | 555 |
| 1 tick | 4,947 | 4,374 | 724 |
| 2 ticks | 4,230 | 3,721 | 776 |

With no wait the phase yields one additional completed trace. It is
a local SANA Winograd INT8 case, operator 0, output 0, position 0,
with five retained input channels under the 16-bit outer profile.
It completes at tick 13 using five returns. The exact search finds
a tick-13 witness with three returns. In the other profiles the
phase primarily avoids work on paths that would later strand a
prefix. The measure aggregates repeated service profiles over
1,908 source, format and receiving-panel records. It does not
represent independent network trials or an improvement in
end-to-end accuracy.

The packed parity observer checks 631,680 64-bit-word contributions
across those records before reusing them across timing profiles.
This counts operand AND/parity work, without treating it as
free or charging a device-specific price. Both the bitplane
traffic and the deadline at which a packet's parity is available
matter to a real attachment to the matrix feeder.

## Reproduction

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50048242558)
checks 19,212 controls and 193 geometry fixtures. The two
unbounded Wan extensions
([first](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50048428424)
and [with range metadata](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50048811039))
hit the hosted memory limit. The
[bounded replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50049080534)
completes all 199 geometries. Two subsequent phase replays finish
the computation but fail JSON export on a NumPy counter
([first](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50049886428),
[optimized](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50050125080)).
The [final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50050610171)
serializes the results, checks 21,965 exact controls and all 199
geometry fixtures, and flags 12 temporal profile searches still
unresolved at the 256-transition cap. Overlapping completed
frontier points and causal control paths are checked against the
previous successful runs. The [archive](index.json) binds all
seven logs, the final data and 111 source and input objects.
