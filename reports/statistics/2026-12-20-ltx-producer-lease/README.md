# Finite producer leases and declared late readers

The [reversible LTX layer comparison](../2026-12-20-ltx-reversible-format-layers/README.md)
showed that a separate FP8 body and exact remainder can gain
when backing is slow, one later reader needs original words,
and the exact alternative cannot keep them in SRAM. This
replay checks the assumption that a producer may hold its
BF16 window until publication. It reuses the authenticated
panel sizes and preserves both previously verified readers.
There is no new quantizer or gain/shift reconstruction.

## Resource contract

One declared 256 B producer staging reservation may be
borrowed for at most a specified number of ticks after input
landing. If a candidate cannot certify its publication by that
time, it uses the local capture slot and pays the local reread.
The modeled lease first drains pending row publications and
blocks younger producers through its own completion. After
encoding, local and backing writes proceed concurrently.
Therefore the capped encoding time plus the larger of the
two write times bounds how long the producer's words stay
owned. All overlapping work outside that contract follows the
original model. Audit the actual time between input landing and
both publications on the simulated shared ports. Reserve the
full local capture whenever one panel cannot borrow. For a fixed
placement, compare using all admissible captures, none of them,
or omitting one. These choices do not change the stored formats.

Probe certified windows of 0, 16, 40 and 72 ticks at 4 B/tick
backing and 1,792 B local capacity. The inputs come from all
320 rows of the earlier experiment, and the per-panel maximum
record extents are used before compiling a placement. Search
fixed multiplicities of exact BF16, exact exponent, mirrored
and split records in ascending and descending order. The
budget-specific choice is compiled from the declared resource
window and reader set. Charge that selector two serial control
ticks. Its common static competitor can still use the same
resource leases and retime the same placement in each window.
It keeps the representation and order across all windows.
The tested bounded menu defines the static comparison.

For an unannounced exact reader set, reserve all six
possible panels and keep the early E4M3 consumer unchanged.
The late descriptor requests either one or all six panels
after that consumer has finished. Use the same FIFO issue
priority for both futures, and compare the actual issued
prefix hashes. This prevents a critical-priority function
from using the later reader set in the early calendar.
The unannounced-reader control is retrospective in its compile
choice of one safe template. Its runtime sees the reader set
only at late dispatch.

## Independent exact control

Run the [ConvNeXt half-slot experiment](../2026-12-20-range-ownership-handoff/README.md)
on the first archived input and independently captured block.
Measure capture ownership from first half-read issue to the
end of encoding. The exact append-only plan has no additional
captured producer buffer. The earlier capture copies the
incoming raw packet without changing the exact FC2 or
gradient readers. A second mode waits for the previous
slab owner before starting the capture. The durations here
are verified calendar traces. They show whether the compiled
schedules respect the same budget at that scope, without a
hardware guarantee that independently scheduled work keeps
the same duration.

The argument-port follow-up subdivides each 32 KiB weight
stage into 4 KiB commands and charges one extra port tick per
command. The matrix program waits for the full stage. Exact
and early-capture controls both get the same chunking option.
Check unchanged matrix issue bytes, argument operands and
result traffic. For the longest capture, classify interference
using actual port intervals between descriptor readiness and
issue.

## Results

A temporary direct conversion of an ordinary narrow panel
requires nine certified ticks in the fenced calendar. Publishing
a local prefix and a remainder through the 4 B/tick port
requires 32 ticks. Publishing a padded exponent packet to
that port can require 64. The archive's indefinite-hold
comparison is an optimistic boundary because it need not
fence publications.

| Possible exact panels | Lease ticks | Guarded choice, mean finish | Common fixed placement, mean finish |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 353.00 | 351.00 |
| 1 | 16 | 264.00 | 311.00 |
| 1 | 40 | 264.00 | 311.00 |
| 1 | 72 | 264.00 | 311.00 |
| 6 | 0 | 552.80 | 550.80 |
| 6 | 16 | 554.97 | 550.80 |
| 6 | 40 | 392.42 | 526.80 |
| 6 | 72 | 380.73 | 518.80 |

For one exact panel at zero lease, the winner places the
remainder in backing. At 16 ticks, the other E4M3 panels can
use the producer and leave enough room for a raw exact
panel in SRAM. The same fixed raw decision reaches the
bound optimum for the 16/72 pair. For the 0/40 pair the best
common recipe among tested ones gives up 49 ticks at 40 in
the capped planning case. For all-six scope, the 40-tick
choice uses four local exponent records and two separately
backed residues. At 72 ticks it instead publishes an exact
exponent record to backing and keeps more raw BF16 locally.
The template selected using the 16-tick size ceiling loses
slightly on the measured row mean after control cost. The
shorter resources do not guarantee a benefit from dispatch.

When the later reader set is withheld, the one-reader and
six-reader execution prefixes are identical for the same
conservative template. For example, with a known 40-tick
lease, that template finishes the early path in the same
328.66 ticks, then completes in 336.66 or 404.66 depending on
the actual late reads. The later workload changes completion.
An early choice cannot release exact information that the
unannounced six-reader continuation may still require.

| ConvNeXt ingress slots | Capture policy | Worst hold, both inputs | Primary finish | Independent finish |
| ---: | --- | ---: | ---: | ---: |
| 1 | Half-slot, 32 KiB weight stage | 135 | 11,789 | 11,781 |
| 1 | Wait for slab owner, 32 KiB weight stage | 135 | 12,589 | 12,589 |
| 1 | Append-only, 4 KiB weight stages | No borrow | 12,832 | 12,831 |
| 1 | Half-slot, 4 KiB weight stages | 33 | 11,265 | 11,248 |
| 2 | Append-only, 4 KiB weight stages | No borrow | 10,750 | 10,757 |
| 2 | Half-slot, 4 KiB weight stages | 61 | 10,659 | 10,634 |
| 2 | Wait for slab owner, 4 KiB weight stages | 39 | 10,692 | 10,699 |

At the original longest hold, the first copy waits 118 ticks
behind an issued weight-stage command on the argument port.
Waiting for the previous slab owner alone cannot shorten that
blocker. Chunking the weight stage enables the half-slot
schedule to fit a 40-tick budget with one ingress slot and a
72-tick budget with two. The append-only control also benefits
from the same weight transaction change. At two slots the
half-slot capture with chunking still improves complete
finish by 91 and 123 ticks over that matched static control.
If its tested hold must fit in 40 ticks, the owner-ready
variant keeps that bound on both inputs at an additional
schedule cost. Neither the absolute lease lengths nor the
held-out graph imply that these clock counts generalize to
a different arbiter.

## Reproduction

```sh
python3 scripts/ltx_producer_lease.py --output result.json
```

[Results](result.json.gz) come from
[run 50597841392](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50597841392)
at `snapshot/ltx-producer-lease-20261220`. The inputs are the
archived layered LTX sizes and two authenticated ConvNeXt
blocks. The work uses software calendar ticks, finite declared
inputs and the shared-resource model.
