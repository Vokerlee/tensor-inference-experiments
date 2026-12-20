# Wan intake failures and the value of advance notice

The [competing-service replay](../2026-12-20-wan-intake-competitor/README.md)
resolved the broad route decision before exact scheduling, but
seven tight capacity cases remained open. The follow-up separates
storage during a launch, retained storage and feedback service.
It then asks whether knowing a competing job's exact phase early
has value at one already verified shared budget.

## Capacity diagnosis

Use exactly the seven unresolved targets from the replay ledger.
Keep the first and final deadlines, intake dates, route, precision,
input reads and reservations fixed. Replay the following controls.

| Control | Retained restrictions |
|---|---|
| Physical | All archived capacity and charged FP32 feedback rules |
| Stable | Capacity before and after each dispatch and at each intake |
| Intakes | Capacity only at mandatory intakes, with FP32 feedback still charged |
| Free feedback | Physical capacity checks and the same FP32 state, but no feedback service |
| Intakes and free feedback | Only the intake capacity and free feedback service |

When the strongest relaxation still fails, apply the capacity test
to each intake separately. This asks if one cut excludes the plan,
even when the arena and service between cuts are optimistic. A
relaxed witness is not a physical schedule. In particular, enforcing
only intake capacity can leave an oversized live set between two
consecutive incoming portions.

## Phase information protocol

Keep the five replay worlds, including no competing job, and
allow at most one competing job in each. For each lowering take
the maximum observed split peak as the common capacity. First
test a pair of shared deadlines obtained by taking the maximum
of the published first and final times. Then require those same
published times separately in each world, without a common
worst-case deadline. Verify that every world admits its target
when the exact phase is known from the start. Also test a single
static schedule that avoids the union of possible reservations,
with no notifications and the strictest applicable deadlines.

In the causal comparison, the scheduler knows the five possible
worlds from the start. In worlds with a competing job, it learns
the exact phase zero, 16, or 48 ticks before that job starts.
Silence at a possible announcement eliminates only that world.
There is no announcement in the control world. Neither port
prices nor addresses change when notice arrives. The study treats
the notification and the choice of a precompiled continuation as
free. The result gives no instruction-set or hardware implementation
cost.

Search over a shared pre-notice execution and separate suffixes.
At any dispatch, all still-possible worlds must allow the same
nonpreemptive operation to complete. A dispatch can cross an
announcement if it fits across the union of those worlds'
reserved intervals. It cannot cross an original compulsory intake.
If waiting to the next announcement would miss an intake, admit
the input first. On notification or absence, retain the current
live state and branch only into compatible continuations.
An audit replays each witness against its actual reservations and
both deadlines. The tests concern finite schedules for a fixed
operation graph at fixed budgets.

## Results

All seven physical failures reproduced. In four, even the
intake-only capacity with free FP32 feedback is insufficient.
One specific intake already forbids the target, regardless of
the capacity limit at the other events. In the other three,
stable-state checking accepts a schedule with the original
charged feedback. Its only extra physical requirement is one
512 B word at launch. Removing feedback service alone does
not admit any of these schedules at the original physical cap.

| Phase and lowering | Target, B | Stable fit | Single intake still rules it out with free feedback |
|---|---:|---|---|
| Early, direct | 4,608 | Yes | — |
| Cut-left and cut-right, direct | 5,120 | No | Intake 11 at tick 2,176 |
| Cut-left and cut-right, Winograd | 13,312 | No | Intake 10 at tick 2,048 |
| Cut-left and cut-right, Winograd | 13,824 | Yes | — |

The stable witnesses use the same arithmetic and timing with
physical launch peaks of 5,120 or 14,336 B. They do not prove
that a destination can overwrite a specific freed bank address
in time. Any such design must identify a released region of
the required size and price the write and read ordering.

At 5,632 B for direct and 14,336 B for Winograd, exact per-world
schedules meet both tested target sets. A single time-fixed
schedule also meets the common deadlines. It completes at
3,580 ticks for direct and 3,602 for Winograd, which is the
worst completion among independently informed worlds. It
cannot retain each world's original completion target while
reserving the union for all of them.

With a signal at the start of the competing job, a shared
prefix and causal suffixes reach the original outcomes in all
five worlds and both lowerings. The tested 16- and 48-tick
advance notices improve neither requirement. These results
price no notification or software dispatch overhead. They
indicate that stronger lookahead has no benefit at these
budgets. The demand for a different timing across worlds
does not by itself establish the need to change arithmetic
or even operation order. The zero-notice Winograd witnesses
retain one operation order for all worlds at their individual
deadlines. The direct witnesses use two orders, without
establishing a lower bound on the number of schedules.

## Reproduction

The [three hosted replays](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50657471584)
used Python 3.12.16 and
[snapshot/wan-intake-information-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/b8db65f75ce3c69226a9d923a2c12c859649ce28).
The [result ledger](result.json.gz) gives capacity relaxations,
identified intake cuts, fixed-time controls, notification events
and checked suffix calendars.

```sh
python3 scripts/check_wan_intake_information.py --case ablation --output /tmp/wan-ablations.json
python3 scripts/check_wan_intake_information.py --case direct --output /tmp/wan-direct-notice.json
python3 scripts/check_wan_intake_information.py --case winograd --output /tmp/wan-winograd-notice.json
```
