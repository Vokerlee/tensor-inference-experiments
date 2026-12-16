# Row-wise result release at a matched byte budget

This experiment replays all patterns from the
[whole-cohort reservation study](../2026-12-16-archived-grn-periodic-service/README.md)
with a one-row reservation and return. The numerical policy, scalar
observation work, input buffering and result memory byte budget stay
paired. The original memory holds four output vectors per cohort
credit. In the row control the same memory can instead provide a
512-byte slot for each active or returning row.

A narrow row takes two matrix issues and a wide row takes three.
Returning one row takes at most two issue times in every setting.
Consecutive matrix completions are therefore at least one readout
duration apart, so a ready row never queues behind an earlier return.
At a new matrix-row launch at most one earlier row is still returning.
Two result slots suffice and the cohort completes one row-return time
after its final matrix issue. This reduces the timed recurrence to
the source credit and matrix phases, with a final row return marker.
The audit checks the reduction by replaying the individual row modes
from the numerical experiment, keeping a result slot through the end
of its return, and checking the period certificate independently.

## Compared against the matched wide path

| Observer service | Best pattern wins with cohort reservations | Best pattern wins with row reservations |
| --- | ---: | ---: |
| Resident, 256 operation units per issue | 101/288 | 80/288 |
| Resident, 1,024 operation units per issue | 156/288 | 144/288 |
| Resident, 4,096 operation units per issue | 174/288 | 160/288 |
| Separate observer read service | 119/288 | 96/288 |
| Fixed split of shared service | 37/288 | 0/288 |

The change in output lifetime speeds up the wide path in 684 of the
1,440 settings and removes 107 apparent adaptive gains. The best
pattern changes in 163 settings. Independent row replay observes at
most two simultaneous result slots. The two tested byte budgets have
the same row-release behavior since even the smaller one can hold four
rows.

For block 1 at tolerance 1/32 and cap one in the split-service example
with four raw credits, coarse reservations gave 480 ticks per period
all wide and 430 for the best mixed schedule. With row release the
wide period is 288 and every pattern is bounded below by the same
288 ticks of producer service. The earlier improvement depended on
the whole-cohort output lifetime. In a separate-read example with
three raw credits, two coarse output credits and an eight-tick row
return, the period stays 288 wide versus 272 mixed with either output
lifetime. The mixed schedule in that case drains the first three
cohorts later and 24 cohorts earlier than wide.

This comparison separates the scheduling benefit of returning rows
from the effect of narrowing their input precision. Its FIFO proof
requires that each row has all contributions ready at its matrix
completion. A lowering with a later vector reconstruction, such as
Winograd with an external inverse, needs its own release constraints.
All rates refer to the declared abstract service and frozen single-image
replay. Physical latency, throughput and energy remain unmeasured.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49773672418)
checks 12,960 rate certificates and row schedules. The
[archive](index.json) contains the witnesses for both the certified
rates and the finite drained windows.
