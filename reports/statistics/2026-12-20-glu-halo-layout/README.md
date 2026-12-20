# Exact spatial carry across GLUMBConv stripes

In the [RAW stripe control](../../2026-12-09-glu-storage-residency.md),
overlapping depthwise windows repeat some of the first pointwise
projection. The recomputed FP32 values could instead stay live until
the second window reads them. This comparison checks the combined
cost of retaining them, increasing the number of stripes and
reloading different amounts of RHS data. It first reproduces all 40
earlier options from the [stored ledger](../2026-12-09-glu-storage-residency/README.md).

## Compared options

Reuse the 32×32 and 8×8 shapes, BF16 K128/N128 matrix geometry, 45
paired expansion groups, depthwise 3×3 on both halves and the nine
output panels of the final projection. Carry preserves the FP32
expansion words before SiLU. It does not move a cast or change a
reduction order. Each retained row is identified by its absolute
coordinate and expansion group. A separate enumerator checks
each future tap use against those held coordinates.

- Recompute the expansion halo while allowing the original BF16
  source overlap to stay in ARG. Source retention is granted to all
  stripe plans.
- Retain a selected fixed set of expansion groups in ARG, in RES,
  or split between them. The address pool reserves two FP32 spatial
  rows per retained group plus two transient row slots per used tier.
  It never allocates a new boundary over an address until all current
  depthwise taps have read the preceding owner. The address audit
  tracks allocation and last read separately at each tier.
- Keep the finite-cache exact materialization from the parent report.
  It does not repeat the pointwise expansion. Select the smallest
  recorded RAW traffic among policies using the same cache capacity.

Both stripe policies may change the monotone stripe boundaries, place
0–32 extra RHS contexts in the named search, and process 9, 5 or 3
output panels per batch. A split in output panels repeats the upstream
work for the new batch. Pinned RHS contexts use charged ARG capacity and
can reduce reloads between adjacent stripes of the same output batch.
The selected options preserve both the 2 MiB ARG and the 2 MiB RES
limits. The addressed audit checks dedicated halo row slots. It does
not measure bank arbitration, physical time, or native arithmetic.

The service comparison charges the matrix issue count, named
general-memory source and RHS bytes and new ARG halo writes and
reads. RES halo reads use the original vector operand interface.
Serial and perfectly overlapped service are two accounting cases,
with explicit DMA and ARG service rates. They grant all remaining
common work and do not implement a timestamped whole-layer calendar.
In particular, full partial-state service, vector SiLU/depthwise/gate
work, bank conflicts, and readiness of the next reader remain outside
the service estimates.

## The 32×32 tradeoff

| Exact plan | Spatial stripe heights | Matrix input vectors | Named general-memory bytes | ARG peak | RES peak |
|---|---|---:|---:|---:|---:|
| Original recomputed RAW | 11, 11, 10 | 678,528 | 62,816,256 | 1,110,528 B | 1,835,008 B |
| Strengthened recomputed RAW | 11, 10, 11 | 678,528 | 60,424,192 | 2,085,376 B | 1,818,624 B |
| Partial carry, best named general bytes among carry options | 11, 10, 11 | 664,704 | 61,341,696 | 2,053,120 B | 1,818,624 B |
| Full carry, 24 ARG groups and 21 RES groups | 8, 8, 8, 8 | 626,688 | 81,395,712 | 2,077,696 B | 2,015,744 B |
| Archived finite RAW materialization | — | 626,688 | 79,112,192 | — | — |

The strengthened recompute plan keeps 32 RHS contexts in addition to
the active one and reads the original source once under the rolling
layout. Partial carry retains 12 expansion groups in ARG, with a
425,984 B addressed boundary pool. It keeps 18 extra RHS contexts
and moves another 2,359,296 B through the explicit ARG carry route.
It saves 13,824 matrix input vectors, before paying those transfers
and the added RHS loads. Full carry uses every expansion row once.
Its four stripes increase named traffic above finite exact
materialization at the same matrix issue count.

| Serial service, DMA / ARG carry | Recompute | Best carry | Materialized |
|---|---:|---:|---:|
| 64 / 256 B per tick | 1,622,656 | 1,632,384 | 1,862,816 |
| 128 / 256 B per tick | 1,150,592 | 1,153,152 | 1,244,752 |
| 128 / 512 B per tick | 1,150,592 | 1,148,544 | 1,244,752 |
| 256 / 512 B per tick | 914,560 | 904,320 | 935,720 |

At 128 B/tick DMA, the partial 12-group layout wins only when the charged
ARG route beats its 256 B/tick scenario. The per-row issue saving is
priced at one input vector per tick. The service margin at 512 B/tick
for the ARG route is 2,048 ticks (0.18% against recompute). Faster
declared DMA can change the best retained group count. None of the
tested perfectly overlapped cases makes carry strictly faster than both
controls at the named costs. The 8×8 shape has no inter-stripe overlap
in the selected plan and gains nothing.

Thus exact lifetime information can remove first-projection work even
when the receiving values must remain exact. Removing that work alone
does not settle whether to buy the extra route or use existing
materialization and weight reuse. An architecture use would need an
addressed vector and RHS service schedule with a positive margin
after partial-state traffic and downstream deadlines.

## Reproduction

[Hosted replay 50650372847](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50650372847)
uses [snapshot/glu-halo-address-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/7f229f628620774535f303c6bfc6492949c72858).
[The compressed ledger](result.json.gz) contains all retained comparison
records (1,008 for 32×32 and 1,170 for 8×8) and the service envelope.
It does not include model weights.

```sh
python3 scripts/glu_stripe_halo.py \
    --evidence reports/statistics/2026-12-09-glu-storage-residency/evidence.zip \
    --output /tmp/glu-halo.json
```
