# Protecting a fixed fallback during attention packet selection

## Protocol fixed before execution

Exact [packet coalescing](../2026-12-16-attention-native-coalescing/README.md)
and [joint schedules](../2026-12-16-attention-joint-packets/README.md)
are already available. Test an unresolved property of the
[common-path guard](../2026-12-16-attention-common-path-guard/README.md):
can the observer finish soon enough that the optimized, exact-fallback
calendar keeps its deadline?

Use each archived two-query minimum-issue schedule as the fixed fallback.
The candidate interleaves the rows on a common admitted packet path.
Keep all candidates certified by the archived grouped scalar check.
The latest protected observation is bounded by the first nonshared
link preparation. Schedule both graphs with a release constraint at
that preparation and leave the identical prefix executable while
observing. Charge time from a separate local observer and track
the minimum bytes of original BF16 data which an observed uncommitted
span would need for fallback. The observer assumes the operands are
ready from tick zero, value summaries are already prepared, and
its only cost is scanning the probability lanes. This is a favorable
budget for a fused observer. It excludes any cost for constructing the
summaries or rereading data beyond the compared storage and throughput.

Test whether an observation that overlaps a compatible prefix still
offers a strict improvement over the known complete fallback schedule.
Check both favorable observer rates and bounded local retention.
The comparison transfers the last-use rule from result buffers to the
location and timing of a pending decision. Its candidates are already
admitted offline. Success would be a realizability witness for a chosen
candidate under one resource contract, not a fully priced
runtime search or a device claim. Failure under this favorable
interface excludes the tested prefix, fallback and candidate menu.

## Results

The replayer matches all 36 fixed fallback completion times, including
actions that bypass the retained value panel and the empty resident
slot. There are eight pair/rate cases with a common candidate faster
than the fallback before paying for the decision. Requiring that
refusal preserve the exact fallback deadline changes the comparison.

| Conditional BF16 retention | Local observer rate | Faster accepted cases with no rejection delay |
|---:|---:|---:|
| 1 KiB | 16 lanes/tick | 2 |
| 1 KiB | 128 lanes/tick | 2 |
| 4 KiB | 16 lanes/tick | 5 |
| 4 KiB | 128 lanes/tick | 5 |

For the head (5, 4), queries (0, 2), denominator 128 and four
matrix ticks, one preparation is shared. The guard checks 1,290 lanes
and requires 2,580 B of BF16 source staging in the raw-retention policy.
At 16 lanes per tick it completes in 81 ticks. The first nonshared
fallback action starts at 129. The two paths therefore finish at
804 and 925 ticks without adding time to refusal. The result at
804 matches the offline joint schedule for this captured case.

The head (5, 0), queries (1, 3), denominator 64 and four matrix ticks
illustrates the opposite result. The 804-tick candidate has no common
initial action with the 1,046-tick fallback. Even at 128 lanes per
tick its twelve-tick observation delays both outcomes, to 816 and
1,058 ticks. It fails the protected deadline. Faster scanning does not
increase the number of successes within the tested capacity choices.

The cap is for unresolved probability spans in a raw BF16 representation.
The baseline is numerically certified and may itself contain FP8.
This cap excludes already required matrix/staging state, intervals,
summaries and source portions outside the observer. It is not a
minimal general state representation. The experiment leaves
candidate discovery, concurrent production of probabilities and paid
fused hardware unspecified. It shows a feasible release date for
specific choices if that observation interface is supplied. The best
joint static schedules remain the offline ceiling, and the 36 cases
repeat selected archived pairs rather than constituting a new held
dataset. A practical decision must still select a compatible pair
of continuations before layout and pay for the signal at real arrivals.

## Reproduction

Run `python3 scripts/compare_attention_protected_path.py` from the repository root.
[result.json](result.json) records the first differing preparations,
ready times, retained bytes and both completion times.
[Hosted run 50538959710](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50538959710)
uses [source 5aca13f5](https://github.com/Vokerlee/tensor-inference-experiments/tree/5aca13f5848d3dcbf250ea59ad177991327b60aa).
