# A late normalized projection with one weight panel

**Decision.** Extra result space can substitute for weight changes. It
does not follow that bank roles have to change at run time. With the
contract below, 49 result banks attain the absolute service floor at the
first archived shape. The same floor is attainable with 37 and a readable
raw suffix in the other store. Free changes erase the time difference.

## What was transferred

Only the four shapes come from the [GRN precision study](../2026-12-22-grn-precision-crossover/README.md)
at `e2837e39a86b239eade8d4021a7a1c86c316a339`. That study and the
[shared producer](../2026-12-20-grn-shared-producer/README.md) address
numerical policies and other cuts. We reuse no timing, rank or error
measurement. The first shape is 3,136 positions by 384 channels projected
to 96 outputs after global response normalization (GRN). All candidates
use the same normalization, output padding and per-row addition order.
This is a finite scheduling calculation on an archived geometry.

## Contract

- The statistic is ready. All three raw BF16 records per position are
  resident in result space. One record has 128 lanes of two bytes. One
  64 KiB bank therefore holds 256 records. The accumulator occupies two
  records, including padding to 128 FP32 lanes. No raw spill, compression,
  re-evaluation, accumulator subdivision or alternate contraction.
- The matrix unit starts with panel 0. Only one weight panel can be
  active. A change blocks updates for a specified number of service
  frames. A row must visit panels 0, 1, 2 in that order. Rows can
  interleave arbitrarily. The last update drains directly to the sink.
- In any frame the vector path can read and normalize one raw record
  in any order. A dedicated 512-record FIFO permits simultaneous read
  and write or direct forwarding to one matrix update. Preparing a
  record releases its original slot. An update can also read a 512 B
  partial and replace it in place, or send a 512 B final vector. Peak
  occupancy is checked across frame boundaries. This assumes separate
  service for the raw read, partial read and destination write, with
  slots freed in the frame immediately reusable. Physical bank conflicts,
  latency and the price of implementing those ports are outside the
  contract. A bank here is a capacity unit.
- Time starts after the reduction and ends at the final drain. The
  change prices 0 and 128 are controls, not device measurements.
  We count no latency savings on the earlier producer or a whole model.

## Prediction and outcome

[The checked source](https://github.com/Vokerlee/tensor-inference-experiments/commit/c7c8fb26f8c8ab0893d63815c628ab3fda03a211)
identifies the solver revision. The explicit predictions are recorded
in [the source PR](https://github.com/Vokerlee/tensor-inference-experiments/pull/4856).
Each case needs 9,408 updates.

| Result banks | Change price | Predicted frames | Minimum frames | Changes | Extra wait | Peak FIFO |
|---:|---:|---:|---:|---:|---:|---:|
| 37 | 128 | 10,432 | 10,432 | 7 | 128 | 512 |
| 39 | 128 | 10,048 | 10,048 | 5 | 0 | 512 |
| 49 | 128 | 9,664 | 9,664 | 2 | 0 | 256 |
| 37 through 49 | 0 | 9,408 | 9,408 | 9,407 in the row schedule | 0 | 0 |

At 37 banks a witness uses runs of 192, 192, 448, 448, 640, 2496, 2496,
2496 on panels 0, 1, 0, 1, 2, 0, 1, 2. At 49 banks the first panel
can run to completion. The peak is exactly four records per row.
Intermediate allocations exhibit plateaus. [All schedules](result.json)
include the peak occupancies and literal replay lengths. Free changes
use a repeated three-run row witness. No other tie-breaking objective
was imposed.

## How to challenge the minimum

The [solver](../../../scripts/panel_release.py) explores panel orders.
Each run advances as many rows as the storage, preparation and preceding
panel allow. Only componentwise maximal progress vectors at equal
elapsed change and wait budgets survive. Moving all extra waits before
the first issue maximizes the preparation lead at every prefix. A
prepared record can be chosen in the order of its future use. The
finite claim depends on those two facts.

The [independent checker](../../../scripts/check_panel_release.py)
compares with shortest paths over individual row depths, a weight
identity and freely assignable credits. This competitor may idle at
any time. It need not commit to a FIFO order. A second check replays
the actual ordered records and accumulator lifetimes. Across one to
five rows, two to four panels, widths 1, 2, 4, extra space zero through
rows plus one, capacities 0, 1, 3 and change prices 0, 1, 3, all 1,746
finite optima matched and both methods rejected 279 impossible cases.
The independent shortest path covers small cases only. All 26 full
schedules were replayed. A matching replay proves feasibility, while
the dominance argument supplies the lower bound for full shapes.

## Stronger ordinary placement

If a producer can deposit the last raw panel of each row directly in
vector-readable operand memory, the 37-bank result store needs at most
three records per row during the first sweep. The extra 3,136 records
fit in 27 operand banks even after reserving the FIFO and two 32 KiB
weight buffers. Consume this suffix last. The first sweep leaves one raw
record and a two-record sum in result space, and later sweeps release
space. This explicit construction attains 9,664 frames under equal
post-reduction read service. It is an analytical control outside the
all-raw-in-result search. The earlier producer must provide that route
and simultaneous workspace, or the cost of copying has to be charged.
A fixed 49/15 split also meets the first projection floor with all raw
records in result space. Neither observation establishes an end-to-end
preference for switchable banks.

## Reproduction

[Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51473905455)
at `c7c8fb26f8c8ab0893d63815c628ab3fda03a211`, merged as
`15b7da5a11caba21ab15fd2b486815cbe562eb7a`. From the repository root
with Python 3.12 and the standard library, run
`python3 -B scripts/check_panel_release.py --output result.json`.
Expected SHA-256 is `9ff1eb34fb7c8ef2f9407991290635c2d5897ed6335c33a1102d9760e5a193ec`.
The source table digest is checked by the script.
