# The downstream service and queue can select the SANA layout

The [archived shared-port calendar](../2026-12-20-residual-k-service-calendar/README.md)
compares three numerically matched SANA projection/residual layouts.
At 32 B/tick, K windows finish the cut earlier, while complete K releases
the first row earlier. The first and last rows alone cannot determine
the finish of an ordered streaming consumer. This replay retains every
read-completion tick for all nine prior layout/dispatch combinations at
both DMA rates. It reproduces all 18 original calendars, including their
task-completion hashes and byte counts.

## Independent ordered consumer

Let (r_i) be the time the original row read completes for logical row
(i), (N) the number of rows and (s) the new consumer's service per
row. Rows may arrive out of order and the consumer uses logical order.
With an independent processing resource and unrestricted staging,
(C_0=0) and (C_i=\max(C_{i-1},r_i)+s). The finish is therefore
the largest of (r_i+(N-i+1)s) over all rows. Each layout can use its
best archived dispatch priority for that objective. The replay evaluates
the integer upper envelope for every (s) from 0 to 4,096 ticks and
cross-checks it against the recurrence on archived rows and small
cases that include inverted arrivals.

At 32 B/tick, K windows lead up to 1,614 service ticks per row.
Complete K leads from 1,615 through 4,096. At the two adjacent prices
the best completion for windows is 2,044,804 and then 2,045,828 ticks.
For complete K it is 2,044,973 and then 2,045,101 ticks. At 256 B/tick,
complete K leads throughout the tested range. In the 81-tick case,
a scale corresponding to the issue count for a 9-by-9 K128/N128
projection without setup, the extended criterion selects the same
layout as the original calendar at either DMA rate.

## Staging and port service

A stage slot holds 2,304 B of BF16 data and is reserved when the row
read starts. It is returned only after the ordered consumer finishes
that row. The next row assigned to the slot waits for this release.
The receiver uses a dedicated compute resource in both controls.
The private-stage control treats the original row read as delivery
to that stage. The shared-stage control charges an added write and
read of the full row to the same 256 B/tick result port as upstream
traffic. Both account for the configured staging bytes in the original
2 MiB result-memory limit. The event audit checks dependencies,
durations, exclusive resource use, and simultaneous stage occupancy.
The quickest of the three dispatch policies can change when these
dependencies are added.

For a 1,696-tick consumer and 32 B/tick DMA, the shared-stage case gives
the following completions. All three upstream layouts are compared at
each of the eight sampled depths in the evidence.

| Stage slots | Stage KiB | K windows | Complete K | Weight stationary and row reassembly |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4.5 | 2,731,785 | 3,436,746 | 3,414,812 |
| 64 | 144 | 2,521,481 | 2,701,498 | 3,283,490 |
| 96 | 216 | 2,412,937 | 2,321,914 | 3,283,490 |
| 128 | 288 | 2,304,393 | 2,066,869 | 3,283,490 |

The switch occurs between the tested 64- and 96-slot configurations in
both stage models. With 96 slots, complete K reserves 537 KiB in the
result store including the stage. With two slots, K windows reserve
1,733.5 KiB including the stage and take 2,731,785 ticks. Across these
two legal configurations, reallocating result memory from partials
to staged rows cuts completion by 15.0% and saves 1,196.5 KiB of
reserved result memory. The tested layout families are frozen. Other K-window widths,
issue orders, and packed buffer placements could produce other points.

Thus a useful early release on an independent receiver can require more
live rows than the hardware can hold with a shallow queue. The service
at which the order changes is much higher than the 81-tick example.
This is a dependency and resource model for a hypothetical next stage.
It gives no measurement of the actual next SANA layer or of device
energy. It does not need input-dependent precision or a runtime
detector, since all the compared schedules preserve the original
projection and residual arithmetic.

## Reproduction

From the repository root:

```sh
python3 scripts/sana_ordered_consumer.py --output /tmp/sana-ordered-consumer.json.gz
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50552056798)
and [complete row and schedule evidence](evidence.zip). The evidence
contains all 18 original row streams, exact integer winner intervals,
sampled rates, both stage placements, and the peak live stage occupancy.
