# Pay for both SDXL branches on one matrix array

The [shortcut frontier](../2026-12-20-sdxl-shortcut-frontier) found
lower service floors with a dedicated reader on selected K512/N256
placements. This comparison checks whether that reader moves the
completion boundary once the two main-path 3×3 convolutions also
occupy the array. It uses the same archived SDXL dependency and the
same BF16 operands, K order and output formats across alternative
schedules. It schedules an interior 32×32 tile with its halo.

## Charged work and common boundary

The replay starts with the first GroupNorm statistics available.
It charges NCHW backing reads at 32-byte alignment, useful-layout
movement, normalization and SiLU service, 3×3 window reads, RHS
fetch and programming, two LHS stages, ascending-K BF16 issue,
FP32 partial writes and feedback, BF16 results, both branches of
the residual addition, scaling and the store. A weight panel is
programmed once per K/N block per tile, across all rows in that
contraction. The main and shortcut use the same matrix timeline.
The extra reader moves only the shortcut's local issue feed off
the shared argument port. It has no additional matrix context.

The early-first schedule consumes the original tile before reusing its
address for normalized values. The main-first early schedule pays for
a duplicate and retires the main result and its statistics reader
before reusing result storage. Both paths charge the projected or
raw transfer into the persistent reservation and its delayed read.
The first convolution writes to backing. The second normalization
uses a barrier that keeps each retained shortcut live between phases.
The modeled tile waits at the local barrier with zero intervening
work from other tiles. This exposes dependencies within one tile
and does not estimate a whole-layer completion time.

The calendar checks precedence, exclusive resources and the expected
118,784 physical matrix issue rows. The conservative working
reservations fit the declared 2 MiB operand and 2 MiB result limits.
Candidates use the previous frontier's fixed row counts and a
retained-only split. Each receives both late matrix orderings and
three dispatch priorities. Capacities and source data are common
between the extra-reader and shared-reader cases. The im2col gather
assumes a line feeder capable of supplying the charged local accesses.
There is no physical bank conflict proof, native numerical replay or
accelerator timing measurement.

## Results

Ticks below are completed audited tile calendars in this model.
The earliest schedule for each port and capacity case is selected
from the same static menu.

| DMA B/tick | Dedicated reader B/tick | Persistent KiB | Late-only ticks | Best ticks | Early rows in best |
|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 128 | 674,528 | 658,576 | 1,024 |
| 32 | 256 | 128 | 674,528 | 658,576 | 1,024 |
| 32 | 0 | 512 | 663,776 | 658,552 | 896 |
| 32 | 256 | 512 | 663,776 | 658,552 | 896 |
| 128 | 0 | 128 | 551,136 | 550,928 | 256 |
| 128 | 0 | 512 | 555,760 | 553,360 | 1,024 |

The dedicated reader removes 8,192 ticks of argument-port service
from the winning schedules at narrow DMA. It improves neither
completion time nor persistent capacity at either tested quota.
The selected shared-port static placement reduces the modeled
tile time by up to 2.37% against the late-only control, including
the two main convolutions. A greater quota does not necessarily
give a smaller tested time. The frozen allocations can use different
working addresses and dispatch orders at different quotas. The
resource floor from a shortcut in isolation cannot justify a port
change after sharing the array with the main path.

The full map has 262,144 rows and its projected values alone occupy
128 MiB. Retaining the 512 KiB per-cohort allocation in every cohort
would require 128 MiB. Even if all 64 MiB were free for this feature,
at most 128 of the 256 cohorts could use that full reservation
simultaneously. The second GroupNorm prevents full-cohort reuse
through its global spatial barrier. This is a capacity ceiling.
No whole-layer speedup is inferred. Reopen an architectural
reader proposal when the local operand feed delays the completion
boundary under an equally optimized shared-port calendar and
the feature still leaves space for the actual live state.

## Reproduce

[Result](result.json) records all paid candidates and the input
digest. [Hosted replay 50559318089](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50559318089)
uses the source archived at `snapshot/sdxl-shortcut-layer-calendar-20261220`.

```sh
python scripts/sdxl_shortcut_layer_calendar.py --output /tmp/sdxl-shortcut-layer-calendar.json
```
