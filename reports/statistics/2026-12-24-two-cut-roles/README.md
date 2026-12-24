# Which records must move across one shared dependency?

**Finding.** For two stores and a single handover, the maximum joint
demand over an early and a late instant predicted both necessary copy
directions in every checked assignment. Changing the production order
on one archived geometry cuts the required movement from 161,920 to
30,360 bytes without changing the simultaneous peak. A third order
reduces the peak itself but requires many selections of resident weights.

## Contract and prediction

All crossing records must survive until their last reader. Inputs use
argument storage A. Partial sums use result storage R. Both stores
accept raw records. A live unit keeps its address except at the event.
A physical slot can change its role only while empty. At zero slack,
allow a temporary unit for an exchange. Counts refer to independently
movable units. A grouped record can straddle the two stores.

At each production boundary i, let P(i) be the set already born and
x(i) the other A demand. At a later boundary j, U(j) are the remaining
records and z(j) is the R load. Record mass is measured in units.
The joint maximum Q takes the largest sum of x(i), z(j) and the mass
in the intersection of P(i) and U(j). Let C be total slots after
fixed reservations, F the flexible budget, D the positive excess of Q
over C, and h the number of unoccupied slots at the event.

The proposed minimum movement is max(0, D − F) from R to A and
max(0, D − h) from A to R. Each instantaneous peak must fit. The sum
of the largest input load and the largest sum load cannot exceed C + F.
These conditions are tested separately from the copy counts.
[The source PR](https://github.com/Vokerlee/tensor-inference-experiments/pull/4858)
records the two projection predictions.

## Independent challenges

The [allocator](../../../scripts/two_cut_roles.py) sweeps a tree of
prefix maxima and assigns batches of units to the latest usable slots.
The [checker](../../../scripts/check_two_cut_roles.py) instead enumerates
all initial and final argument subsets. It tests loads directly, allows
either net direction of change and prices copies by the number of
membership differences. It does not use Q to choose those subsets.
It also evaluates every pair of instants directly for unit traces and
replays the constructed assignments and vacancies. All counts and
witnesses are in [result.json](result.json).

| Family | Profiles with release order and capacity | Feasible budgets | Infeasible budgets | Both directions needed |
|---|---:|---:|---:|---:|
| Exhaustive monotone | 910,473 | 3,412,794 | 2,653,111 | 15,887 |
| Seeded nonmonotone | 2,500 | 11,954 | 6,639 | 415 |

For one to four units, capacities from the record count through two
extra units, the first row covers all monotone input and sum profiles
that fit each phase separately, every release permutation and every
flexibility budget. The seeded row covers three to seven units. An
additional 3,508 budget checks split unequal-width records into unit
jobs only in the oracle. The combined 6,088,006 comparisons had zero
disagreements. These are combinatorial instances, not model inputs
or statistically independent samples.

## Application and control

Reuse only the first [panel geometry](../2026-12-24-panel-release/README.md)
at `6a172c53f3e3397cc59be38f5ff6c4a04eeffe39`. The graph expands
3,136 rows into three panels, waits for a global statistic and contracts
in panel order per row. Input and residual each occupy 192 bytes per
row, a raw record 130 bytes including scale, and a partial 384 bytes.
Reserve 32 KiB of a 41 × 64 KiB budget for a second resident weight.
The remaining 2,654,208 bytes include a fixed 602,112-byte residual.

| Order | Simultaneous peak | Fixed payload with zero copies | Minimum copied bytes at 2,654,208 | Critical counts, born / released |
|---|---:|---:|---:|---:|
| Complete panel sweeps | 2,621,696 | 2,816,128 | 161,920 | 6,272 / 3,136 |
| One resident return | 2,621,696 | 2,684,568 | 30,360 | 5,260 / 3,136 |
| Overlapping resident groups | 2,214,146 | 2,408,448 | 0 | 0 / 6,272 |

The return splits expansion panel 2 after row 2,124. Finish panel 3
before revisiting panel 2. In the last row of the table, complete
expansion panel 1, then alternate panels 2 and 3 for each row.
In contraction alternate panels 1 and 2, then sweep panel 3. Panel 2
belongs to both groups. The critical pair in that case contains no
surviving raw records. The private input and sum demands alone set the
fixed minimum. These are full-size assignment replays. The exhaustive
oracle covers only the small instances. No search for the fastest
global schedule, port conflict model or measurement of accuracy,
silicon latency, or energy is implied.

## When this fails

If copies are allowed before all records exist, a new value can
occupy a just-vacated slot. The reverse count can then overestimate
the required traffic. If a slot cannot be changed while full and
there is neither a vacancy nor exchange storage, the model may
underestimate the hardware needed for a swap. If a final use can move
through the statistic, recompute the lifetime sets.

## Reproduction

The [hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51480442396)
checked `68ccfd34d4297129895f63339decf4913e169018` merged as
`1672e0e5ff490de1e2e486aab9ba3dd1030f4046`. From the repository root
with Python 3.12 and no external packages, run
`python3 -B scripts/check_two_cut_roles.py --output result.json`.
Expected SHA-256 is `548869aabda708a3e5e12f4e26b824134dc657808015eb1dd5a9418926bceacd`.
