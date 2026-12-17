# When a dynamic precision report can arrive before wide fallback

The replay puts an ordered observation request on the same link as
protected wide operands. A wide 256-byte half uses sixteen 16-byte
transfer beats. Each protected message has an integer release and
issue deadline, with freely splittable beats inside its interval.
A phase of the observation has its own release, deadline, and minimum
gap from the preceding phase. Source, observer and fallback clocks
come from the archived scenarios specified below.

## Exact observation window

For each contiguous tick interval, subtract the required protected
beats whose complete legal windows lie in it from its capacity.
Placing an optional beat at tick t spends one unit of slack in each
interval containing t. With contiguous protected windows, nonnegative
slack on every interval is equivalent to feasible assignment of all
protected beats.

Placing each optional beat as early as these slacks permit gives an
exact schedule for an ordered chain with minimum phase gaps. Moving
the next chosen beat earlier can increase work only in intervals which
include its new time and exclude its old time. Those intervals end
before any still-unplaced chain beats. As long as the chosen prefix
fits, such a move preserves a feasible continuation. This permits
retiming the protected messages while still meeting their original
deadlines. Mirroring the service calendar and phase order gives the
latest time at which the chain's first phase can become available.
A common capacity trace can have zeros. Protected messages with
individual holes in their legal windows require a different bound.

The small audit includes a case where moving one wide transmission
from tick one to tick zero admits an observation that the frozen
latest-wide schedule would miss. The tested captured schedules give
the same outcomes with both planners. The exact test still distinguishes
lack of feasible service even at release zero from a delayed report.

## Learned GEMM and the vector receiver

The [protected cohort capture](../2026-12-17-protected-cohort-schedule)
contributes 48 ConvNeXt V2 projection row pairs and their sound
numerical verdicts for the diagnostic receiver y0 + t y1, t in
[0, 1], at the 1/64 budget. Thirty-five pairs admit the packed
operand numerically. They recur across 24 transport settings
(1,152 pair instances, of which 840 have a positive verdict).
Each replay queries one guarded tail while keeping the other
rows' original wide deadlines.

| Cause or outcome for a positive verdict | Pair instances |
| --- | ---: |
| Shared report and narrow operand meet the original deadlines | 420 |
| Shared report can fit with an earlier release | 210 |
| Shared report cannot fit even at release zero under these wide deadlines | 210 |

An instantaneous sideband for the ready verdict permits the same
420 commitments in the tested scenarios. Precisely 603 positive
verdicts become numerically available by the wide issue clock, before
the report and packed data transfer are priced. All feasible shared
reports lead to a feasible packed delivery on their positive branch
under the modeled two-tick speculative encoding assumption. The
ready verdict allows the simulator to replace the remaining wide debt
only if the 260-byte packet and all other protected operands still
fit. This test tracks previously transmitted wide bytes as sunk work.
The report and its cutoff say nothing about a particular input's
numerical eligibility until the verdict is available.

## Convolution with source-dependent release spacing

Use the [bank-feeder segments](../2026-12-17-operand-link-reservation)
from implicit im2col and spatial Winograd replay on LTX-Video.
The eight-operand segments carry their original spacing and
wide issue deadlines. Overlay coarse/full traffic lengths and
early-stop decisions from [Wan metadata](../2026-12-17-protected-metadata-allocation)
as independent replay inputs. The LTX timing traces and Wan numerical
fixtures describe different tensors and networks.

A full request consists of one upload. A conditional request reserves
coarse upload, one tick of local evaluation, a one-beat acknowledgement,
and suffix upload after zero or two additional propagation ticks.
All phases must fit before the control deadline if refinement is required.
An early stop leaves the acknowledgement and suffix slots available.
Only metadata traffic changes on an early stop. The source probe work
has already been paid.

| Feeder scenario | Profiles per feedback delay | Full message fits | Conditional chain fits, zero extra ticks | Conditional chain fits, two extra ticks |
| --- | ---: | ---: | ---: | ---: |
| Prepared implicit im2col | 720 | 0 | 0 | 0 |
| Prepared spatial Winograd | 720 | 360 | 360 | 180 |
| Resident operands, both lowerings | 1,440 | 0 | 0 | 0 |

In the prepared spatial Winograd fixture, the lost 180 cases all use
256 B/tick and the earlier target. The two-tick additional delay
precludes a chain even if its first phase is ready at tick zero.
Resident operands saturate the protected schedule earlier. Within
cases where both protocols fit, the useful rank-16 depth-four and
rank-96 depth-six cutoffs reduce realized metadata traffic from two
to one beat and nine to six beats, respectively. Shallower settings
can add traffic through framing and feedback. The Wan certificate
selects no narrow representation in this corpus, so there is no
observed benefit versus wide execution without querying.

## Verification

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50107370349)
checks 1,603 controls, using enumeration of transfer assignments
to check the earliest chain and its latest feasible release. It
preserves 96 GEMM deadline profiles and 5,760 convolution transport
profiles. Three successful runs agree on their overlapping numerical
and timing outcomes. The [index](index.json) binds 58 archived source
and input objects. These results concern fixed wide deadlines and
modeled link service. They exclude physical latency, energy, full-model
task quality and computation saved by avoiding probes.
