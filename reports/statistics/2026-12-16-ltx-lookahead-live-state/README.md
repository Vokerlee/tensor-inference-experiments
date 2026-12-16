# Live storage for causal LTX lookahead

The replay composes the [certified LTX panel choices](../2026-12-16-ltx-causal-normalized-codes/README.md)
with the [panel-major producer model](../2026-12-16-conv-panel-lifetime/README.md).
It keeps eight N128 panels, alternating panel order by stripe.
Each lookahead decision is rebuilt in the actual order. The
final arriving panel stays exact and the RMS rejoin releases
the other stored panels. Increasing stripe populations repeat
the 160 archived call-0 positions as a controlled input mix.
This models capacity and service for a hypothetical workload
at the recorded LTX normalization boundary.

## Pending panel options

The original panel and an already chosen prefix give each
candidate format a minimum required energy for the future
suffix. The choice with the smallest width whose threshold
is met reproduces the one-panel lookahead decision. A wider
candidate requiring at least as much energy as a narrower
one can never be selected. Nonzero thresholds are rounded
outwards to an eight-bit significand and a separate exponent.
This changes three of 320 traced forward/reverse choices of
row plans at 1/64 and none at 1/16 or 1/32.

| Policy | Pending representation |
| --- | --- |
| Exact | Retain the archived exact BF16 panels |
| Immediate | Commit a format using the current prefix certificate |
| Raw lookahead | Retain the source panel until its successor's energy is available |
| Encoded lookahead | Retain the candidate codes that appear on the size/cutoff staircase |
| Hybrid on pending size | Choose the lower pending size between raw and encoded lookahead |
| Hybrid on transition peak | Include the largest candidate allocation in the raw-retention cost |

When only one format is possible it commits immediately. Encoded
lookahead selects its already materialized record in place.
Raw conversion allocates the chosen representation before
releasing the raw copy. The ledger prices a four-byte cutoff
record for each nonzero threshold and 24 nominal bytes of
moment state per active adapting row. Raw staging is priced
at two or four bytes per scalar. The four-byte mode prices
storage and does not change the archived BF16 arithmetic.

The producer model includes array and inverse service,
weight prefetch, and the original five-stage argument and result
scratch. The final producer wave includes the normalized output
write and release of its cohort. A separate sensitivity uses
zero or 16 vector service tokens per declared receiver action.
One action is a model unit. This does not estimate the cost of
the fitted quantizer or the indicated moment precision on
silicon.

## Capacity and service

The grid has 1,080 matched settings for each policy, with
bank capacities of 2 MiB apiece for ARG and RESULT.

| Policy | Settings fitting both banks | Lower RESULT peak than immediate | Higher RESULT peak than immediate |
| --- | ---: | ---: | ---: |
| Exact | 240 | — | — |
| Immediate | 464 | — | — |
| Raw lookahead | 400 | 120 | 960 |
| Encoded lookahead | 464 | 0 | 1,080 |
| Hybrid on pending size | 472 | 120 | 960 |
| Hybrid on transition peak | 464 | 0 | 1,080 |

The eight capacity wins of the pending-size hybrid occur at
1/64 with two-byte raw staging. For direct convolution, a
four-site stripe, 24 calls and an eight-unit cohort, the
RESULT peak moves from 2,116,688 to 2,006,388 bytes.
Always retaining the encoded candidates instead requires
2,205,468 bytes in that setting. For a spatial Winograd
case at 16 calls and the same stripe/cohort, the peak moves
from 2,099,846 to 2,033,659 bytes. At 1/16 and 1/32 all
lookahead policies have higher peaks than immediate selection
in the matched grid. No jointly feasible lookahead case has
a shorter modeled completion than its immediate comparison.

The policy minimizing the worst conversion overlap for one
pending panel selected encoded records for every staged
panel in this grid. The pending-size policy instead selected
raw retention on 1,872 of 2,240 staged row/panel decisions
across both arrival orders at 1/64 with two-byte raw staging.
This explains why the locally conservative peak rule can
have a larger stripe footprint. It prices a transient that
can occur away from the busiest producer epoch.

The [successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49866054354)
checks 512 threshold-frontier controls, both conversion
overlaps, the forward source choices and 6,480 service/retention
cases. The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49865718765)
stopped at a row-field lookup before scheduling. Both logs
and the complete outcome table are in the [archive index](index.json).
The result is a conditional scheduling and storage model.
It gives no device measurements, calibrated energy costs, or
claims about actual BF16/FP32 rounding on the target.
