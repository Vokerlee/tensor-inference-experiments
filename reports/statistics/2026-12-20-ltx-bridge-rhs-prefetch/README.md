# What crosses the LTX residual-pair timing boundary

The [connected pair replay](../2026-12-20-ltx-spatial-pair-service/README.md)
prices both SFC46 convolutions, their RMS/modulation/SiLU bridge,
and the final residual. This comparison checks whether the bridge
can hide cold RHS transfers early enough to improve the same
two-layer endpoint. It also checks how much argument capacity is
actually needed to avoid another cold-weight pass.

## Matched model

Use the native 128- and 256-pixel geometry, same encoded coefficients
and K order, and all previous static source choices. The stallable
menu includes pauses, deeper rings, deadline-ordered reads and
direct capture. The continuous menu uses the
[archived FIFO controls](../2026-12-20-ltx-nonstallable-ingress/README.md)
with their original 256-byte arrival cadence, bank waits and FIFO
reservations. Require both the intermediate bridge output and
the final residual result. Keep the 2 MiB result arena and the
same steady-state argument and result service. The BF16 skip and
the materialized intermediate need at most 512 KiB at the bridge.
The first convolution finishes its inverse transform before the
bridge starts, so its work buffers are available for this phase.

The cold RHS paths use 4,096 B/tick, as in the original comparison,
and a separate 256 B/tick diagnostic profile. One RHS block is
33,280 B. Split the boundary into its input read, vector arithmetic
and output write. Compare these three static schedules:

- Start the cold Conv2 RHS stream after the bridge.
- Prefetch only during the bridge arithmetic, with the bridge's
  reads and writes excluding prefetch.
- Allow prefetch throughout the bridge using a separate transfer path.

Prefetch moves only whole RHS blocks. The first Conv2 batch uses
the same slots as the no-prefetch comparison. Every block is still
charged and the ordinary slot-reuse dependencies follow the first
issued contraction. The second convolution does not start before
its activation dependencies. These controls do not attempt
to overlap the two convolution layers' activation transforms.

The original 4,096 B/tick times and reservations reproduce for
the published continuous controls. A second diagnostic charges
the source read pass but sets the transform arithmetic to zero.
It reduces the first packet's ready time without altering the
modeled numerical output, and shows whether a much cheaper
preparer could make boundary prefetch valuable.

## Model results

With full transform service, boundary prefetch changes no pair
completion and no selected plan at either RHS rate or resolution.
The independent-path control also produces no gains. For instance,
at 128 and 4,096 B/tick, 40 blocks fit the prefetch window, but
the original RHS path can already stage those 40 blocks in
360 ticks. The first K256 operand is ready at tick 3,077 relative
to the start of Conv2 preparation. Advancing the RHS launch
leaves the later critical work unchanged. With the source
arithmetic priced at zero, reducing the transform charge from
2,676 to 800 ticks still yields no prefetch improvement on either
of the two tested full-budget shapes.

| Resolution | RHS B/tick | Continuous source, argument budget | Best final ticks |
|---:|---:|---:|---:|
| 128 | 4,096 | 2 MiB | 211,830 |
| 128 | 256 | 2 MiB | 1,262,728 |
| 256 | 4,096 | 2 MiB | 847,320 |
| 256 | 4,096 | 1.25 MiB | 849,048 |
| 256 | 256 | 2 MiB | 2,908,680 |
| 256 | 256 | 1.25 MiB | 3,998,516 |

At 256 with the slower RHS path, the larger argument budget
lets each convolution use batches of four and four patches.
At 1.25 MiB the fastest verified schedule uses three, three
and two patches and reloads the weights for one additional pass.
The completion difference is 1,089,836 modeled ticks. Changing
the RHS launch time within the bridge does not change this
weight inventory.

## The two-batch capacity boundary

For continuous 256-pixel ingress at 256 B/tick, the best full
budget witness reserves at least 1,543,040 bytes for four
patches and two RHS credits. Replay just above and below
in the same static menu.

| Argument budget | Best patch batches per convolution | First bridge / final ticks |
|---:|---|---:|
| 1,543,039 B | 3, 3, 2 | 1,998,576 / 3,993,056 |
| 1,543,040 B | 4, 4 | 1,460,548 / 2,917,000 |

The same route and timings win with or without prefetch at
both budgets. The best two-batch schedule at the threshold
finishes only 8,320 ticks later than the 2 MiB schedule.
The capacity step identifies a logical byte threshold in this
layout and fixed batch menu. A device must round the reservation
to its allocation granularity. It is not a claim that one
physical byte materially changes device timing. The replay
supports reserving space for the larger batch before adding
a boundary prefetch mechanism in this cold-weight regime.

## Reproduction

The [ordinary profiles](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50666644615)
use `09632e194cabbeda39fa99a233dc504832da3926`.
The [source floor replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50666785563)
uses `7c00449704de0223fe666dcaae2ec7eb1b8a2c84`.
The [capacity boundary](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50666912515)
uses `snapshot/ltx-bridge-rhs-prefetch-20261220` at
`c4dd75cc7524a1837d659c1dc5852975e196726d`.
[Archived outputs](result.json.gz) hold input digests and the
per-layout numbers, including selected batch widths, credit,
front-end reservations and the first and final output times.
All results are modeled ticks for the residual pair.

```sh
for resolution in 128 256; do
    for rate in 256 4096; do
        python3 scripts/check_ltx_bridge_rhs_prefetch.py --resolution "$resolution" --rhs-rate "$rate" --output "/tmp/ltx-$resolution-$rate.json"
    done
    python3 scripts/check_ltx_bridge_rhs_prefetch.py --resolution "$resolution" --rhs-rate 256 --source-floor --output "/tmp/ltx-floor-$resolution.json"
done
python3 scripts/check_ltx_bridge_rhs_prefetch.py --resolution 256 --rhs-rate 256 --budget-witness --output /tmp/ltx-budget-witness.json
```
