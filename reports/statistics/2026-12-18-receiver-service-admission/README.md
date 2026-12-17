# Finite lookahead for a shared vector receiver

A vector normalization shares service with operations that release
finite state back to the matrix producer. Starting a ready
normalization can fill that state and stop the matrix array.
Deferring it can also lengthen completion or keep result storage
occupied. This replay holds the operand work and numerical
representations fixed and changes only the admission of ready
normalizations. Direct hardware implicit im2col and temporal
Winograd are both present in the Wan check.

## What the two checks observe

The [Wan panel replay](../2026-12-18-wan-panel-batching) releases
one fungible partial credit per completed vector update. During
the proposed pause the check bounds new issues using the free
partial credits, the next issue time and up to four known
descriptor gaps. Unseen gaps cost at least one tick each.
It counts the resume clock because an update starting on that
clock has not yet returned its credit. The separate result pool
can also become full. Starting normalization releases its two
panel-result slots, which is an effect with its own calendar.

The [LTX inverse replay](../2026-12-18-ltx-streamed-inverse-service)
assigns handoff slots to individual tiles. The check compares two
short schedules for the announced plane completions of the
current batch, with and without the proposed receiving operation.
It stops when the matrix acceptance times have stayed equal and
the remaining handoff state has recovered, or at batch end.
An unfinished horizon without recovery leads to deferral.
The early termination rule is audited against the rest of the
same batch for every accepted insertion. Both counterfactuals
hold later normalizations out. A result link or result-pool
reservation may still delay a following batch.

A timed progress rule can override either check. LTX tests age
thresholds of 16 and 64 modeled ticks; Wan tests 4 and 16.
The threshold allows dispatch on an opportunity after that age
and does not preempt ongoing operations. Test attempts and
announced descriptors inspected are recorded. The priced
scenario adds one tick of shared service to an accepted guarded
start and includes that tick in the admission decision.
Rejected attempts use a separately provisioned observation
path in the model. These charges are scenarios rather than
measurements of ready-time observability or circuit cost.

## Experimental boundaries

The LTX check fixes the fastest archived streamed horizontal-first
order for each baseline case. It sweeps 120 RMSNorm calendars
using result caps of 16, 36 and 64 KiB, preparation pitches one
and four, a one-tick matrix issue and a four-tick returned
vector. The existing arithmetic records provide the same
receiver-error evidence for all policies. The shared consumer's
updates-first control starts normalization only if it can finish
before the next known inverse update, or after the final update.

Wan reuses 120 completing archived calendars, on three convolution
layers, with alternating panel order, different batch sizes,
one or two destinations per update tick, and a finite result pool.
It compares an eager normalization policy, a policy that gives
priority to an eligible update, and the admission tests. The
Wan updates-first control makes its decision from the currently
eligible updates. It does not reserve a gap before a future update.
The two systems have different lower bounds on what the scheduler
must observe, and their priority controls match their respective
event boundaries.

## LTX benefits in part of the grid

The eight-plane check with a 64-tick age threshold, and zero
charged start overhead, reaches RMSNorm sooner than the faster
of the two simple shared policies in 45 of 120 calendars,
ties in 35 and finishes later in 40. The largest saving is
92 ticks and the largest regression is four. With no announced
planes, the largest regression rises to 93 ticks. Increasing the
lookahead to 32 changes some diagnostic decisions and gives
the same completion times in this grid. With the 32-plane check
and one tick charged at admission, the corresponding differences
span an 85-tick saving to a six-tick regression. Reducing the
age threshold to 16 leaves 15 strict improvements, with a
maximum saving of 30 ticks.

On call 23 at 36 KiB, preparation pitch one, both streamed
policies below use the same array issue order and the same 96
prepared RHS loads. Buffered and direct results are included
from the parent comparison at that resource point.

| Policy | Ticks through RMSNorm | Plane-handoff stall ticks |
| --- | ---: | ---: |
| Eager shared stream | 1,962 | 112 |
| Updates-first shared stream | 2,038 | 0 |
| Eight-plane guard, zero charge | 1,870 | 0 |
| 32-plane guard, one tick charged | 1,877 | 6 |
| Buffered inverse, eager shared service | 1,897 | 0 |
| Packed implicit im2col | 2,409 | not applicable |
| Stream with dedicated normalization | 1,850 | 0 |

The updates-first stream leaves the producer unaffected by
normalization and still completes later than the eager stream.
The short guard avoids those plane stalls while allowing some
normalizations before the last inverse update. It inspects
36 announced plane descriptors across 16 tests on this call and
takes seven guarded starts. It makes no progress overrides
before the final drain in this case.

## Wan is a negative control for the same design choice

The zero-charge, four-descriptor check improves 78 of 120
calendars versus eager normalization and ties the other 42.
Against the better simple policy, which is updates-first in
this menu, it ties 12 and loses 108. Its largest loss is
40 modeled ticks. The four-descriptor check with a one-tick
start charge loses in all 120 against that baseline, by up to
100 ticks. Looking ahead reduces the number of age overrides
from 705 to 270 relative to the zero-descriptor check, but
does not improve completion times in these calendars. It
inspects 26,055 descriptors across 9,780 tests on the 120 cases.
The proper baseline matters more here than choosing a wider
forecast.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50167689112)
checks 13,500 short fungible-credit calendars and
540 named-handoff calendars, then executes 120 LTX and 120 Wan
replays. The synthetic fungible test has 642 conservative short
lookahead decisions and no false admissions. Full lookahead agrees
with the literal checks. Replayed baseline clocks and issue or
return geometry are matched against the frozen archives.
The two completed runs agree on all shared result fields.
The [manifest](index.json) binds their complete logs and 40
source and input objects.
The outcome is conditional on the declared lookahead interface,
service prices, numerical contract and capacities. Device timing,
energy and task quality were not measured here.
