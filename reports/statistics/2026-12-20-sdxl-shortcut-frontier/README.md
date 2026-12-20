# The SDXL shortcut can retain a projected result across the main branch

The [SANA control](../2026-12-20-sana-residual-bank-last-read)
keeps the original skip through a late vector addition. The
[GRN control](../2026-12-18-grn-retention-service) changes the
representation retained across a global normalization dependency.
Here we test another dependency in the [SDXL decoder trace](../2026-12-01-decoder-source-consumers).
The skip itself has a matrix projection before the vector join.

## Native dependency

The shape-only trace contains two channel-reducing shortcuts. The same
source is read by GroupNorm and a 1×1 convolution. The projection feeds a
single residual addition. The intervening main branch contains another
GroupNorm with spatial dependence. The first normalization's statistics
scan is too early to release the raw source. The counterfactual early
schedule shares its final normalization read with the shortcut and
charges the subsequent matrix argument service separately. Both placements
use the same BF16 inputs, weights, output width and per-output K traversal
as each other. The trace contains no captured operand values or timing.

| Source shape | Shortcut | GroupNorm, shortcut, add event IDs | Raw extent | Projected extent |
|---|---|---|---:|---:|
| 512×512×512 | K512/N256 | 103, 110, 111 | 256 MiB | 128 MiB |
| 256×1024×1024 | K256/N128 | 133, 140, 141 | 512 MiB | 256 MiB |

## Static comparison

Every raw input already exists in backing. Late projection rereads any
unretained input and forwards the BF16 shortcut to the join. Early
projection stores the output and reloads it at the join, or keeps it in
a persistent reservation. Both spill bytes and later reads are charged.
The split chooses a fixed row subset for early projection and allocates
the same persistent bytes between raw and projected data. It exhausts
the row counts and allocations for a 1,024-row cohort. The late path
receives the same retention budget.

Before adding timing, a spilled projected row costs two transfers of
its 128- or 256-channel result. At exactly half the original width, this
is equal to a late reread of the original row. With a persistent
reservation of B bytes, projected retention can remove up to 2B of
backing traffic, whereas raw retention can remove up to B. These are
bounds for the shortcut's transfers under the stated backing assumption.
The whole projected maps exceed 64 MiB by factors of two and four.
Even if the entire 64 MiB were free for retained results, at most
half or one quarter of the respective projected maps could stay there.
The model's capacity is persistent through the late reader. The second
GroupNorm prevents recycling a one-cohort reservation for every cohort
before the join.

## Service envelope

Each early or late phase prices physical BF16 K128/N128 issue, weight
programming, argument bandwidth, DMA transfers and FP32 return. The
early phase accounts for the shared final normalization read. The late
phase charges the common vector join throughput. A dedicated 256 B/tick
operand read is compared at the same retention capacity.
Within each phase, the model takes the maximum of the resource service
times. It grants ideal overlap, resident weights, free fan-out control and
a compatible layout for sharing the normalization read. The envelope
does not schedule the main branch, group-by-group norm reduction, layout
conversion, scratch conflicts or post-projection epilogue dependencies.
A modeled result is a service floor for that fixed partition of work.

| Shape K/N | DMA B/tick | Extra reader B/tick | Persistent KiB | Late floor | Early floor | Best static split floor |
|---|---:|---:|---:|---:|---:|---:|
| 512/256 | 32 | 0 | 0 | 36,864 | 32,768 | 32,768 |
| 512/256 | 32 | 0 | 128 | 32,768 | 25,600 | 25,600 |
| 512/256 | 32 | 0 | 512 | 20,480 | 15,360 | 14,336 |
| 512/256 | 32 | 256 | 512 | 20,480 | 11,264 | 10,240 |
| 512/256 | 128 | 0 | 512 | 13,312 | 15,360 | 13,312 |
| 256/128 | 32 | 0 | 64 | 16,384 | 12,288 | 12,288 |
| 256/128 | 32 | 0 | 256 | 10,240 | 5,376 | 5,120 |
| 256/128 | 32 | 256 | 256 | 10,240 | 5,120 | 4,608 |
| 256/128 | 128 | 0 | 256 | 4,352 | 5,376 | 4,352 |

The all-late plan attains the best service floor on both shapes at
128 B/tick. At 32 B/tick, the added reader only changes the best floor
in three of the six shape/capacity pairs. For K256/N128 it has no effect
with 64 KiB, but lowers the floor by 512 ticks with 256 KiB. For K512/N256
with 128 KiB it lowers the floor by 1,024 ticks. With 512 KiB it lowers
the floor by 4,096 ticks. These are resource comparisons among schedules
with the same inputs and retention budget. Comparing their floors cannot
establish a feasible time or rule out a better interleaving. The
architectural follow-up is confined to the cases where compiler placement
already has a candidate and the port can change the limiting resource.

## Reproduction

[Result](result.json) records the source digest, capacities, phase charges
and optimal static counts in all 36 scenarios. [Hosted replay 50558649531](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50558649531)
runs the audited graph and finite enumeration from
`snapshot/sdxl-shortcut-frontier-20261220`.

```sh
python scripts/sdxl_shortcut_retention_frontier.py --output /tmp/sdxl-shortcut-frontier.json
```
