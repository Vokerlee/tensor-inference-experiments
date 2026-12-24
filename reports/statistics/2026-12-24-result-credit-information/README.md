# A result slot and the need for future eligibility

[Scheduling group](../../guide/topics/schedule.md) · [Earlier panel control](../2026-12-24-interleaved-volume-return/README.md) · [Static numerical control](../2026-12-24-ltx-static-return/README.md)

## Question and prediction

Given a fixed stream order, can a controller transfer work from the
matrix producer to the vector consumer as each input becomes known,
matching a planner that sees every legal transfer in advance?
[The forecast](https://github.com/Vokerlee/tensor-inference-experiments/pull/4880)
separates unlimited slots from finite reservations. This is a new
analytical fixture. It does not reuse numerical measurements from
the two earlier comparisons.

## Calendar and checks

Each job reserves a named ring slot at producer start. The slot is
available on consumer completion, including a same-tick handoff.
The producer and consumer each serve one job at a time in the same order.
A legal transfer takes a ticks off production and adds b to consumption.
Taking it never changes future eligibility. The current flag is visible
before commitment. All base durations and total counts specified below
are public.

1. With one slot per job, a controller stores a scalar credit computed
   from the base producer prefix and consumer suffix. Compare its stop
   rule with every legal action subset on 18 seeded duration lists at
   each length one through nine and every eligibility mask. **18396**
   comparisons agreed on the optimal finish.
2. With depth d, one anchor precedes g groups. Each group consists of
   two decisions followed by a fixed reset. Insert d−2 mandatory unit
   jobs between consecutive main jobs. Set a = b = d. For a common
   vector time r at least d, the anchor and three producer times are
   r, r+1, r+d and r+2d−2. Compare the ring calendar with the predicted
   saving of d−1 for selecting the first decision or d for selecting
   only the second. **49968** calendars agreed for depths 2, 3, 4, 5,
   8 and 16, g in {1,3,6}, r in {d,d+7}. A fixed choice of the first
   decision with one extra slot saved d in every group.
3. The second decision is optional only when its later flag is one.
   A minimax recursion alternates current decisions with allowed flag
   revelations. It evaluates terminal ring calendars without the
   predicted savings formula. At depths 2, 3, 5 and 8, lengths 2, 4
   and 6, every public count k of ones gave exactly min(k,(d−1)(g−k))
   ticks above the informed deadline. For balanced inputs enumeration
   also checked that distinct flag words force different actions before
   the first differing flag is revealed.

| Depth | Groups | Ones | Deadline with advance knowledge | Best worst case without it | Fixed choice at depth + 1 | Incompatible words |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 23 | 24 | 22 | 2 |
| 8 | 6 | 3 | 361 | 364 | 358 | 20 |

The independent object here is the calendar and adversarial decision
recursion relative to the formulas. The checks are not independent
workload evidence. The durations, legality pattern and reservation
discipline are explicit assumptions. No physical latency, energy or
cost per observation is estimated. A streamed lookahead can replace
a one-time message if available on time. The number of incompatible
words is not a storage lower bound for such a signal.

## Reproduce

[Code revision](https://github.com/Vokerlee/tensor-inference-experiments/commit/3c40b9bf1ed7c41f5c5d9f7c014278a68062d2a0) · [Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51547447611) · [Counters](result.json).

```sh
python3 -B scripts/check_credit_information.py --output result.json
```

Only the standard library is needed. The output SHA-256 is
`2031f67ebd51dc053780dd8dd149a76678f228c7f83911fe069bc755bb622808`.
