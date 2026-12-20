# A static source pause beats added read service on an LTX residual pair

[The decoder bank transfer](../2026-12-20-ltx-decoder-bank-transfer/README.md)
found that four concurrent group reads can prevent raw overwrites in
an unpaused 1,024-channel LTX burst. This comparison checks whether
the faster intake survives the following SFC46 preparation, GEMM
and vector stages. It uses the two convolutions of the first decoder
residual block in the complete 128 and 256 work records.

## Static calendars and storage

The existing spatial SFC46 source transform uses a 6 × 6 spatial
patch for each of three temporal taps. Since 1,024 channels is a
multiple of 256, each exact K256 group lies within one temporal
tap. It can be gathered, transformed and scaled independently.
The tested schedules keep the archived coefficients, K order
within each plane, packet scales and result inverse. The replay
uses the coefficient support and encoded packet counts, with no
new numerical decoder execution.

The source phase uses the archived eight groups with 32 B words.
Compare the following static source schedules.

- A deeper ring accepts all 864 stripes, then copies the input.
- A 512-row ring pauses just before each overwrite, copying the
  oldest stripe to staging.
- The same ring pauses after each 288-stripe temporal tap, reading
  its four K256 groups contiguously in preparation order.
- The same ring accepts the full burst and reads each stripe in
  two independent four-group phases during writes. It drains the
  remainder at full width after ingress.

Each copied raw word is held through a charged local read into
the preparer. Bound the raw staging reservation throughout
admission and delay the next patch when it would leave insufficient
argument SRAM for two prepared RHS blocks. Reserve the complete
encoded batch and its scales in that same 2 MiB budget, in
addition to the source ring and a gather stripe. Give the
cold RHS prefetcher the remaining whole block slots. RHS service
is 4,096 B/tick, rounded per block, followed by one issue per
modeled tick. The zero-cost RHS case is a service control with
the same physical layout.

Charge the existing source and inverse supports as explicit
linear forms, paying one multiplication and addition per term,
a local scratch pass, source scaling and packet writes. This is
a deliberately unfused implementation at the declared 128
lanes/tick and 256 B/tick local paths. The source group costs
2,676 ticks before its input capture and packet write. Match
plane-major and K-major projection orders, paying FP32
feedback when required. For each front end, compare fixed batch
sizes up to the 2 MiB result limit, including plane results,
spatial outputs and the residual operand. A full layer boundary
charges the RMS, modulation and SiLU path and BF16 movement,
and the two-convolution endpoint charges the residual add.
The boundary is a conservative barrier. Cross-layer overlap,
RTL details and the actual cost of a new bank pathway remain
outside the schedule.

## Completion of the connected pair

| Resolution | RHS service | Deep ring | Pause at overwrite | Pause by tap | Independent four-group read |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Cold | 213,246 | 213,470 | 212,022 | 212,450 |
| 128 | Free service | 196,976 | 197,532 | 194,672 | 195,492 |
| 256 | Cold | 843,718 | 844,220 | 841,360 | 842,180 |
| 256 | Free service | 787,904 | 790,128 | 778,688 | 781,968 |

At 256 with cold weights the winning static route uses batches
of seven and one patches. The result arena includes the residual
reservation and rules out an eight-patch batch. On the first
patch, the independent-read route finishes writing at tick
864, compared with tick 1,440 in the tap-paused schedule. Yet
the first K256 packet for the matrix path is ready at 3,360
instead of 3,155. Full-width reads while the producer waits
assemble the first complete K group sooner. The cold two-layer
gain over a deeper ring is 2,358 model ticks for the tap-paused
schedule, approximately 0.28%. No tested case needs the extra
read service to achieve its best finish.

At 128 with cold weights, the tap-paused witness also reduces
provisioned ring, copy and encoded bytes plus two RHS slots by
108,544 B relative to the deeper ring. The performance witness
can use spare slots beyond the two reserved in this comparison.
At 256 with cold weights, both plans use essentially the full
argument quota for the seven-patch batch. A smaller source ring
frees room for staging and therefore does not reduce the
configured arena in that case.

The outcome depends on the producer being allowed to pause at
tap boundaries. A nonstallable producer still needs independent
read service or a larger ring for the overwrite constraint.
The comparison supports selecting a static producer cadence
with knowledge of the lowerer's first complete operand. The
absolute results are model ticks for the same encoded pair and
the specified vector implementation rather than whole-decoder
timing.

## Reproduction

[Recorded schedules, capacities and route choices](result.json.gz)
from [hosted CPU replay 50602872125](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50602872125).
Tested source snapshot `snapshot/ltx-spatial-pair-service-20261220`.

```sh
python3 scripts/ltx_spatial_pair_service.py --output /tmp/ltx-spatial-pair-service.json
```
