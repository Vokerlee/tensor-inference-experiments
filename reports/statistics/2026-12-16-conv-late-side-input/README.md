# Preparing convolution operands before a late receiver input

The [dense INT4 witness](../2026-12-16-conv-receiver-choice) provides a
common source and two states of the ReLU side input. At a receiving MSE
budget of 1/256, direct im2col is the only admissible lowering in the
threshold state and Winograd is the only one in the first-column active
state. The side input value remains hidden until a declared arrival
time. Each valid mode uses the prepared weights and source-readiness
vector from the [composed service schedules](../2026-12-16-conv-composed-service).
The 192 selected settings have a 6×6 source and four output tiles.

## Preparation and control

Before the side input arrives, the same source reads can complete
regardless of the branch. A serial preparation resource can also
materialize a prefix of direct LHS tiles and a prefix of Winograd LHS
tiles. Each whole-tile preparation is noninterruptible and must finish
before the label. Matrix issue and LHS transfers start at or after the
label, once the path is admissible. Release the operands of the path
that was not selected. Both weights are warm in the memory account.

A dynamic program stores the earliest completion of every pair of
prepared prefixes. It extends an earlier pair by one tile after that
tile's source becomes ready. Once the side input arrives, only the
prepared prefix of the selected path affects its service. The algorithm
minimizes the worse of the two cohort finish times, then their sum,
then discarded preparation, among plans that respect live memory and
a worst-case discarded preparation budget. The wait control keeps the
same source progress and begins path-specific work at the label.
Capacity includes a common source copy, both RHS views, prepared
operands and conservative scratch and post-label result reservations.

## Results

For C64, K128, an aligned single-port bank, two matrix slots per issue,
and input/inverse rates four and two, the first source patch is ready
at 52. With the label arriving after 64 more slots, the optimal plan
under a 32-slot discarded-work cap prepares one direct and one
Winograd tile, completing at slot 104 before the label at 116. The two
prepared LHS tiles occupy 9,216 bytes.

| Receiving state and admissible path | Wait for the side input | Prepare both prefixes | Preparation slots discarded |
| --- | ---: | ---: | ---: |
| Threshold receiver, im2col | 328 | 308 | 32 |
| First-column active receiver, Winograd | 348 | 316 | 20 |

The same times 308 and 316 are attained by independently optimizing
each branch if its identity is known during preparation, while keeping
the same restriction on LHS dispatch. In the shorter-wait control
at 32 slots, there is time for either preparation. The optimizer
prepares Winograd and yields 296 and 284, versus 296 and 316 when
waiting. The independently attainable times are 276 and 284 in
that case, so one common plan cannot reach both.

| Wait after first source patch | Discarded-work cap | Improvement in the worse finish time | Improvement in both finish times |
| ---: | ---: | ---: | ---: |
| 16 | 32 | 0 / 192 | 0 / 192 |
| 32 | 32 | 88 / 192 | 16 / 192 |
| 64 | 32 | 88 / 192 | 80 / 192 |
| 64 | 64 | 152 / 192 | 96 / 192 |
| 96 | 64 | 152 / 192 | 144 / 192 |

Each row limits speculative LHS operands to 16 KiB, separately
from the declared 2 MiB argument/result checks. The experiment
compares deterministic arrivals and a finite constructed accuracy
contract. Work discarded by a branch is reported as preparation
service, with no energy conversion. Hardware timing, early matrix
speculation, uncertain arrival times, and model-level accuracy
remain outside this comparison.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49716039716)
independently enumerated 48,192 candidate prefix orders, replayed
34,560 selected plans, checked post-label precedence and storage
bounds, and rejected three modified records. The
[indexed archive](index.json) contains the orders selected by the
optimizer, their results and the audit.
