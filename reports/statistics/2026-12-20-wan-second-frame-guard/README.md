# Placing the observer before the packing deadline

The [first-frame replay](../2026-12-20-wan-frame-observation-deadline/README.md)
showed how two precompiled Wan placements can preserve the best
exact finish on six archived spans. The first frame alone sometimes
selects a route that cannot finish on a changed suffix. This test
holds the **16 KiB, 32 B/tick, 640-tick intake** geometry fixed
and checks a two-frame decision, including its shared prefix addresses
and a worst-case reservation for future frames.

## Frozen recipes

The fast recipe starts with two raw landings. Its command sequence
comes from the original fast training span with the group packing
decision released at the second landing. The slow recipe uses the
exact common static placement timed on the other training span.
Its address search fixes the raw arrivals to the fast recipe's
two addresses. Both recipes can then share the same initial physical
state until dispatch. Route selection uses two packet exponent-range
bounds at the existing 3168 B threshold. Choose the fast recipe only
when both observations are below or equal to that threshold. No held
span is used to set a threshold, a command sequence or an address.

Compare free observations, 18 serialized ticks after the second
landing, and nine ticks after each landing. The observation after
frame one can use the gap before frame two. At frame two, a plan
that packs both frames before admission of frame three has 496 ticks.
The two pack operations cost 306 ticks plus the sum of packed
lengths divided by 32 B/tick. This leaves 5792 B for that sum
with nine observer ticks on the second landing, and 5504 B with
18. The first training span needs 5600 B. These are service
bounds for that command order, separate from physical storage.

With the same work and fixed slots, nine ticks per landing preserve
4592 ticks on the three more compressible spans and the exact static
finishes of 5180, 5194 and 5184 on the other spans. The common
placement with per-span retiming needs 5146–5148 ticks on the first
three spans. All 18 ticks after the second landing block the second
pack in each of the three fast spans.

## Changed suffix and reserve

In a controlled length replay that preserves only the first frame,
the second observation selects the slow recipe and finishes at
5180 ticks, matching the optimal modeled finish. Preserving both
first frames defeats the guard. Starting logical recovery when the
first differing frame has fully landed, with perfect disclosure
of the remaining sizes at that point, finishes at 5250 versus
5148 for the optimum. The slow recipe could have reached 5148
from the common raw prefix. Recovery starts from the fast
recipe's attained logical state. Its addresses and any mechanism
for predicting the suffix are outside that optimistic recovery.

The fixed fast slots overlap if the known 3104 B bound for
the second compressed frame is substituted for its observed 3008 B
length. This shows why merely fitting the actual held inputs
cannot certify the guard. To test a conservative placement,
set the two known lengths to their admitted upper bounds and
use a common upper bound for frames packed later. Test the largest
sizes for the whole command order, preserving the initial raw slots.
Feasible timing and address lifetimes at that corner imply feasibility
at smaller sizes for this fixed trace. Arrival times stay fixed,
all other durations and extents are monotone in packed sizes,
and the same destinations and live intervals can be used.

A separate reserve search sets all unobserved lengths to the raw
size and charges observations inside the exact serial state search.
It searches for a route whose first two landings match the common
prefix and whose later decisions never require compressed storage.
The best logical finish is a lower bound for implementing such a
conservative route. Independently search for its physical addresses.

Reassigning addresses with the known bounds 2592 and 3104 B
makes the fast trace feasible for a common bound up to 3040 B
on its two later packed frames. The modeled finish at that
corner is 4600 ticks. At 3072 B the same command order misses
an intake boundary at Winograd operation `plane-0-2`.
Substituting 3168 B for both early frames already misses the
pre-third-frame packing window. The envelope is conditional
on the later bounds, which are unavailable at dispatch.

For the unrestricted suffix reserve, the minimum logical finish
is 5154 ticks at the 2592/3104 B corner, with 32,256 bytes of
backing traffic in the winning logical witness. This is slower
at that corner than the observed 5146–5148-tick static finishes
on the more compressible archived inputs. The physical search
hit its visit limit for the fastest corner witness, leaving its
address feasibility open. The result supplies no faster
certified route for arbitrary suffixes at this budget.

## Scope and reproduction

All clocks are model ticks. The observer service is a model input,
and both branches use the same exact arithmetic. The four held
spans come from the same archival setup. Changed suffixes use
controlled size vectors.

```sh
python3 scripts/wan_second_frame_guard.py --output result.json
```

Use the same inputs and NumPy as the first-frame replay.

The [result archive](result.json.gz) is from
[run 50592594511](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50592594511)
at `snapshot/wan-second-frame-guard-20261220`.
