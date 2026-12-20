# Redirecting exact GLUMBConv halo at the result port

The [halo layout experiment](../2026-12-20-glu-halo-layout/README.md)
found a partial-carry tradeoff that depends on the price of routing
FP32 returns through ARG. This replay freezes the 32×32 shape, the
11/10/11 stripe cut, the 12 retained expansion groups, and the 18
pinned RHS contexts. The recompute control has the same stripe order
and 32 pinned contexts. The shape, data types, and group order do
not depend on the result of the replay.

## Declared bank and consumer contracts

ARG and RES each expose one or two independently addressed banks,
one 256 B operation per bank per tick. Consecutive lines are
interleaved across banks. Both exact stripe modes use the same
two-vector return queue, 128 B/tick DMA, weight programming policy,
one source-vector issue opportunity per tick and depthwise input
service. Absolute producer row and group identify each retained
halo. It stays at its allocated address through the last reader.
The model uses the existing 2 MiB reservoirs and checks the named
address extents, including the result queue.

- **Recompute** streams all patch expansions and retains only
  the original input overlap. It pays the regular charged FP32
  returns and matrix partial-state accesses.
- **Staged carry** writes the completed expansion return to RES,
  then reads it from RES and writes it into the halo pool. The
  depthwise line store reads these halo data from ARG.
- **Direct carry** sends the completed expansion to its ARG address
  at the final K slice. The two beats still occupy ARG; only the
  intermediate RES write and subsequent reread disappear.

The replay assigns each read and write to a bank tick before issuing
consumer work. It charges source writes, RHS writes and programming,
LHS reads, expansion and contraction partial reads/writes, depthwise
input, gate-plane publication, and final output reads by the next
consumer. Dependencies drain at context switches. The first-read
metric is the first complete result row delivered after the first
stripe's last projection panel drains. It is a demand from a
declared receiver, not the earliest mathematically possible delivery.
Relocating the regions by one address color leaves the results equal.

Exactness here is an identity of row owners and original arithmetic
boundaries. The replay does not execute recovered model values or
measure a real matrix pipeline. It grants the vector arithmetic behind
the named operand service and does not model context prefetch,
inter-stripe overlap, residual joins or downstream layers. The
materialized comparison uses a separate optimistic full-plane
context-order skeleton with the recorded finite-cache byte count.
It grants free vector/gate processing and output delivery.
One limit overlaps the non-RHS cache traffic; another serially
charges those bytes at 128 B/tick. This prices the archived materialized
route under explicit assumptions. It is not a cache-bank event trace.

## Model results

The table gives first consumer delivery / final delivery. The
materialized column is final time of the optimistic skeleton /
its serial non-RHS-traffic accounting, and has no comparable
consumer-delivery timing.

| ARG / RES banks | Recompute | Staged carry | Direct carry | Materialized, final estimates |
|---|---:|---:|---:|---:|
| 1 / 1 | 1,365,891 / 4,064,307 | 1,368,963 / 4,013,135 | 1,365,135 / 4,005,479 | 3,203,280 / 3,664,672 |
| 1 / 2 | 932,676 / 2,768,145 | 935,748 / 2,743,085 | 934,212 / 2,740,013 | 2,060,442 / 2,521,834 |
| 2 / 1 | 1,365,891 / 4,064,307 | 1,367,427 / 4,008,527 | 1,363,599 / 4,000,871 | 3,203,280 / 3,664,672 |
| 2 / 2 | 932,676 / 2,768,145 | 934,212 / 2,738,477 | 932,676 / 2,735,405 | 2,060,442 / 2,521,834 |

The direct route always charges the same 3,072 ARG halo write
beats as staging. Direct return removes 3,072 intermediate RES
write beats and 3,072 copy-read beats. It saves 3,072 to 7,656 model
ticks versus staged carry and 28,132 to 63,436 versus recompute at
the final delivery. With one ARG bank and two RES banks it still
misses the recompute control's first delivery by 1,536 ticks. Two
ARG banks restore the first-delivery deadline in that case, with
no extra bank granted to the direct route relative to the control.

The finite full-plane RAW reference has better modeled completion
even under its serial cache-traffic accounting, given its credited
vector and egress work, while its first generated row arrives after
2,057,373 or 3,198,165 ticks at the final projection panel. The
experiment therefore supports a conditional early-delivery schedule,
not a blanket throughput claim. It also distinguishes a free copy
from a direct return: the latter still competes for the shared
argument bank.

## Reproduction

[Hosted replay 50651133524](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50651133524)
uses [snapshot/glu-halo-reference-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/c2393254b228196a4bd8bc4aa46d1bbe1de8d658).
[The bank ledgers](result.json) preserve the placement colors,
source and weight totals, result beats, and the materialized reference
for each scenario. The replay also checks matrix issue and halo
traffic against the preceding artifact at matched budgets.

```sh
python3 scripts/glu_halo_port_calendar.py \
    --parent reports/statistics/2026-12-20-glu-halo-layout/result.json.gz \
    --arg-banks 1 --res-banks 2 --output /tmp/glu-halo-ports.json
```
