# Does SDXL GroupNorm reconstruction survive banked input and a spatial barrier?

The [shared-source comparison](../2026-12-20-sdxl-groupnorm-shared-source/README.md)
uses the same exact raw halo for GroupNorm1 and the projected
shortcut. Its best tile schedules benefit from separate vector
and argument service. Check the same decision with addressed
operand reads, and compose the resulting tile calendars around
the common GroupNorm2 fence.

## Matched model

Use the original 512-channel shortcut cut, 32×32 interior tiles,
BF16 input, channel-first K128 lowering, existing GroupNorm1
statistics, and equal matrix, vector and DMA rates. Reapply the
[existing rolling bank gather](../2026-12-20-sdxl-groupnorm-stream/README.md)
to both main convolutions. Each 32 B word stores 16 channels
at one spatial position. Pad each slab to rotate its origin
across eight banks. Use the same input word sets for raw and
normalized 3×3 halos. Also enumerate each shortcut's eight
16-channel words per K128 issue, with the appropriate interior
position and row start. Bank reads are charged before the
original LHS transfer on the same operand path. Reserve the
padding for the active halos and any late shortcut rows, plus
the largest rolling gather. This models a named LHS read
discipline. The DMA and RHS controls retain their original
aggregate service.

Recompile every static placement in the archived map menu at
DMA 32 B/tick, and the original tile menus at 128 B/tick. Give
the same physical layout to one-time in-place normalization,
paid staged reconstruction, and fused reconstruction with
and without coupled ports. Compare the first-phase Conv1
completion, release across the spatial fence and final tile.
The strong static comparator may change its allocation and
dispatch order. Timing remains conditional on the arithmetic
and published-statistics assumptions of the shape archive.

Compose the banked 32 B/tick phase calendars at 0, 8, 16, 32,
48 and 64 MiB of configured persistent shortcut budget with
the old pooled allocation rule. The best final-time frontier
is separate from a constructive conservative replacement:
replace a static tile only if the new tile uses no additional
persistent state and its Conv1 completion, fence and tail
are all no later. Preserve tile order in each phase, so the
first output and the last pre-fence contribution keep their
deadlines. Count aligned halo overlaps on a 2×2 interior
neighborhood and charge each tile its own reads. This is a
serial phase model with one working tile and no claimed
inter-tile reuse or external spill interference.
