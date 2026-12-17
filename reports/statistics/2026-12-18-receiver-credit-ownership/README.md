# Credit ownership and release visibility in matrix/vector pipelines

The [shared-receiver audit](../2026-12-18-receiver-service-admission)
found different effects of lookahead in LTX and Wan. This follow-up
changes one storage rule at a time in each existing replay. The
matrix job order, arithmetic, vector operation counts and operand
traffic are retained. The controls ask whether the same number of
slots can serve a different owner, and whether earlier retirement
is visible to an operation that can allocate them.

## LTX handoff ownership

The streamed inverse reserves nine N128 FP32 vectors per live
tile and panel, two of which form its horizontal-to-vertical
handoff. In the named case those two vectors accept only the
next pair of the same tile. In the pooled case they can accept
the next pair of any active tile. Both cases reserve the same
maximum number of pairs from the same result budget. The pooled
replay uses the free time of the earliest compatible pair and
keeps the vertical operation order. It retains the original
weight and result-credit constraints and does not change the
spatial results or accuracy evidence.

The equal-service comparison charges no extra clock for choosing
the pooled slot. A separate sensitivity incurs one extra
horizontal-service tick for each handoff write. It moves the
visibility of the new pair by the same increment. This price
does not determine the area, port counts, metadata bandwidth
or energy required to support flexible routing physically.

| Vector-service policy | Pooled, no extra tick: faster / tied / slower | Pooled, one extra tick: faster / tied / slower |
| --- | ---: | ---: |
| Shared, normalization first | 45 / 75 / 0 | 40 / 0 / 80 |
| Shared, updates first | 0 / 120 / 0 | 0 / 0 / 120 |
| Dedicated normalization | 0 / 120 / 0 | 0 / 0 / 120 |

With shared eager service the pooled version cuts handoff stall
time in 60 calendars. End completion benefits in 45. On call 23
at 36 KiB, with preparation pitch one, the time through RMSNorm
falls from 1,962 to 1,866 ticks and the 112 handoff stall ticks
go to zero. The RHS loads remain 96 and peak reserved result
state stays 9,216 B in all three versions. The one-tick charge
moves that call to 1,867 ticks. Across the grid, however, the
priced pooled version can regress by up to 176 ticks relative
to the named baseline. The dedicated and updates-first cases
have no modeled handoff stall to amortize the extra service.

## Wan result retirement

Wan's joined normalization consumes two panel results. Compare
returning those two credits at dispatch and returning them at
completion, with the same result-pool size and issue order.
The controls retain direct implicit im2col and temporal Winograd,
with archived activations and prepared RHS payloads from three
layers.

In the shared service case the normalization and the update
that allocates a result slot require the same vector unit.
The unit is occupied throughout the normalization interval.
The update can next allocate at completion, after the credits
have retired under either convention. This is a timing
equivalence under the stated event order. Occupancy counters
can still change. With independent update and normalization
units the earlier credit may be used. The four-job literal
control checks a case where this opportunity changes completion.

For each of three shared policies, moving retirement from
dispatch to completion changes neither final completion nor
matrix stall time in any of the 120 calendars. Peak returned
vector occupancy changes in all 120 normalization-first
calendars. In the independent-unit control using learned
calendars, all completion times also tie, while peak result
occupancy changes in 36 and peak returned-vector occupancy in
120. The four-job synthetic calendar makes the distinction
observable. Dispatch retirement completes in 25 ticks with
independent service and completion retirement takes 29.
With shared service both retirements complete in 29 ticks.

## Finite allocation controls

The static controls put allowed slot sets on a two-level tree:
four named leaves, two disjoint pairs, and the global pool.
For a fixed pause, completed-state slots remain occupied and
each new request needs one compatible slot. Counting all
forthcoming requests in each subtree against its free slots
is necessary and sufficient on that tree. The control checks
this condition against direct enumeration of complete matchings.
A global count alone can admit an infeasible combination even
when the total free count covers all requests.

With one request to commit before future requests are announced,
the controls also compare concrete placements with the robust
subtree rule. Each ancestor of the committed slot must have a
strictly positive margin over its maximum compatible-subtree
demand among the declared futures. The path condition guarantees
that every future still has an allocation. It does not imply
that all further placements can be committed online without
learning which future is materializing.

The laminar condition agrees with literal matching in all
12,672 static cases. The global count alone admits 624
unmatchable cases in that enumeration. Across 16,345
first-placement controls, the subtree-margin test agrees
with the exact set of robust placements. In 360 cases each
possible continuation is separately matchable but there is
no single first placement that protects all the alternatives.
These counts concern the synthetic state space.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50169292009)
uses 120 LTX and 120 Wan archived calendars. Three successful
runs agree on all shared result fields. The [manifest](index.json)
binds the logs and 32 frozen source and input objects. Modeled
times use fixed issue, link, inverse and vector service.
No new neural inference, device energy or wall-clock
hardware performance is measured here.
