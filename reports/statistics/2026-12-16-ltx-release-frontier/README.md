# Compact release-time frontiers for FIFO service

Extend the [two-row optimum study](../2026-12-16-ltx-two-row-service-optima)
to four simultaneously admitted rows. Use the first four rows of the
first and last eight-row cohort in each resolution, call and affine
fixture stratum. Fixed post-SiLU certificates determine payload sizes.
A serial producer forms panels, and a serial work-conserving FIFO
vector receiver releases complete rows at their service finishes.
Producer arrivals, codec service and capacities are declared controls.

At fixed producer prefixes the dispatched vector suffix consists of
rows whose producer work is already complete. Any of those rows
still waiting behind the running row can run without further input
delay. Hence all future releases are recoverable from the producer
clock, the last scheduled vector release and fixed service durations
of the dispatched rows. The model stores those two clocks per timing
label. It retains incomparable labels at each prefix vector. A label
at an earlier producer time can replace another if, when waiting until
the second producer clock, its final scheduled release is also no
later.

The exact search compares blind admission using bounds for every
pending write, next-write admission with its actual width, and
admission with every remaining width known. The latter is separately
verified with physical buffer capacity only. The producer-clock-only
comparison keeps one earliest producer clock per prefix, with release
time as a tie breaker and an oldest-first fallback.

## Results

| Producer readiness | Cases | Order improves blind service | Current width improves optimum | Future widths improve optimum further | Clock-only pruning loses in at least one mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm | 72 | 0 | 23 | 0 | 0 |
| Staggered | 72 | 3 | 23 | 0 | 4 |

The largest frontier has four incomparable labels. In the warm
LTX-256 channel-pattern case at 2,304 bytes, next-write width knowledge
moves the minimum final completion from 87 to 78 modeled slots.
In a staggered case at 2,816 bytes, producer-clock-only pruning
loses three slots in next-write mode even with the oldest-first
fallback. The synthetic controls verify that strict dependence
on release clocks and strict benefit from knowing future widths
are both possible under the stated contract.

The independent checker reconstructs each temporal profile using
full release vectors and checks all 432 exact minima by time-indexed
reachability, including explicit idle events. The [full-vector producer
run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49742186414)
and [compressed producer run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49742400512)
agree on every optimal completion time. The latter archive carries the
compressed source and evidence. Both runs use fixed numerical choices.
The modeled clocks do not measure accelerator time, energy or the
cost of learning a width. A receiver with future side-input waits
or shared-port constraints needs additional state.

The [verification record](index.json) binds the source and retained records
to the compressed run.
