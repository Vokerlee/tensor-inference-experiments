# Which memory interfaces admit the entire timeline?

The [five-cut rule](../../../scripts/temporal_store_roles.py) matched
the [physical assignment oracle](../../../scripts/check_temporal_store_roles.py)
on every tested wiring. The distinction from [placement at one event](../2026-12-24-two-cut-roles/README.md)
is the timing of copies. An operation may need a transfer before another
record is born. Even with both data directions present, a switch command
can compete with the copy it is supposed to avoid.

## Device and oracle

The capacity is C units. Of these, a − F slots are dedicated to
arguments, C − a to results, and F can start in either role and switch
once from argument to result after releasing their occupant.
Every intermediate unit can use either role. Additional input and sum
demands use the corresponding private slots or configured slots.
A boundary has quotas for copies to arguments, copies to results
and switches. A flag makes switches spend a to-argument credit as
well. One exchange register and serialized access inside a boundary
are allowed. A change of role under a continuing value still requires
a paid transfer, including when its address is unchanged.

The cut program predicts either no implementation or three limits
(L, U, D). For each physical pair 0 ≤ F ≤ a ≤ C it predicts feasibility
exactly when a ≥ L, a − F ≤ U and F ≥ D. It computes a circulation
cut for each membership of the two ends of the timeline and a fifth
cut pricing accessible switch windows.

The independent checker enumerates named slot placements for every
live record at each frame. Slots can be sorted once by their switch
time, with the last switching first in address order. Thus arguments
occupy a nonincreasing prefix. Continuing values keep the same address
or pay for movement to the opposite store. All switches and movement
charges are checked at each boundary. No cut or fluid occupancy
calculation decides whether a physical assignment exists.

## Results

| Set | Calendars checked | Wiring decisions | Feasible wirings | A fixed split works | Some flexibility required | No feasible split |
|---|---:|---:|---:|---:|---:|---:|
| Exhaustive | 40,536 | 243,216 | 121,842 | 28,134 | 2,680 | 9,722 |
| Seeded including paired controls | 10,059 | 125,725 | 67,879 | 7,288 | 715 | 2,056 |

The last three columns count calendars. The exhaustive set has three
frames, two slots, zero to two jobs with any nonempty interval, all
private demand pairs that fit at each frame and six choices at each
of two boundaries. The six modes are no service, a unit in either
single data direction, a unit of switching only, all three independent
and all three with shared switch service.

The seeded set uses 6,000 three- or four-slot draws of three through
seven frames. When the original is feasible and contains intervals,
the checker also forces every window to share switch service. In
115 paired cases this removes every feasible wiring. Paired checks
are conditional and may duplicate their originals. Counts do not
estimate rates for deployed networks.

In 94 exhaustive cases and 29 seeded checks, D strictly exceeds
L − U among cases requiring flexibility. For example, with capacity
two, one record lives across a change from one input to one partial.
There is no transfer service. The slot vacated by the input can change role.
The region (1, 1, 1) excludes a fixed split even though the endpoint
bounds alone would permit it.

In 400 separate trials three invocations each had three alternative
calendars. For each trial the common-device algorithm returned the
same optimum (fewest flexible slots, then smallest a) or impossibility
as intersecting direct wiring sets. In 47 trials there was no common
device. These menus are formal inputs, not alternative implementations
of a verified numerical graph.

## Limits and replay

[Raw outputs and witnesses](result.json) preserve the direct counts.
Each interval is half-open. The four window fields are to-argument
credits, to-result credits, switch credits and the sharing flag.
The test assumes free initial configuration and never switches an
occupied bank for free. It does not cover switching a slot back,
indivisible multiword tensors, contention inside the boundary or
whether a trace is a legal lowering of a particular trained network.

[Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51482937998)
used `c9d70d06fc9f588ef97aa9925b9f7d5a57d9145e`, merged as
`5f8a6c865dea4dbaab6d76dc38ab4b013e809a90`.
With Python 3.12 and the standard library, run
`python3 -B scripts/check_temporal_store_roles.py --output result.json`.
Expected SHA-256 is `ad91213d3d3757a2047cbc3a5689c9e81882c0b3740f3a77f7b2fd24a7504eb4`.
