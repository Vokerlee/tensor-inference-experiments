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

## Results

The [bounded CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50643775521)
reproduces the selected unbanked static and fused schedule digests
before charging bank reads. The banked mapping adds a 5,696 B
reservation. Its 3×3 operands use the same word-address gather
for raw and normalized activations. The shortcut reads spread
one word to each bank for each K128 row. The strongest static
plan can change after the bank charge.

| DMA B/tick | Shortcut quota | Best static fence / final | Fused fence / final | Staged final | Coupled final |
|---:|---:|---:|---:|---:|---:|
| 32 | 128 KiB | 440,416 / 658,576 | 435,760 / 653,920 | 697,768 | 743,009 |
| 32 | 512 KiB | 425,696 / 653,664 | 425,520 / 643,680 | 687,528 | 732,769 |
| 128 | 128 KiB | 351,588 / 550,932 | 360,121 / 539,117 | 583,221 | 628,360 |
| 128 | 512 KiB | 344,932 / 547,588 | 359,097 / 538,093 | 582,197 | 627,336 |

All numbers are modeled ticks. At 32 B/tick both fused cases
meet the static fence and final deadlines. The higher quota
leaves only 176 ticks before the fence, despite gaining
9,984 ticks on the final result. At 128 B/tick and 512 KiB,
Conv1 alone finishes earlier (325,305 versus 340,836), but the
first phase is 14,165 ticks late at the fence. The shortcut
and dependent traffic must complete too. Thus a rule that
checks only Conv1 and the final output would admit that route
under a hard fence deadline. The staged and coupled routes
lose the matching static comparison on all four profiles.

The serial map model checks a 256-tile composition with the
32 B/tick DMA and one working tile. At 32 MiB persistent
capacity, replacing all 256 static tiles with the banked
fused recipe while keeping 128 KiB per tile moves the last
Conv1 completion from 112,730,112 to 111,496,704. The first
post-barrier output moves from 112,964,656 to 111,772,720.
Final time goes from 168,595,456 to 167,403,520, a 0.71%
improvement. The unconstrained pooled frontier finds the
same finish at that budget. At 64 MiB a more aggressive
redistribution has a faster final time than the conservative
per-tile replacements. Sixty-four MiB is an upper comparison
quota and does not reserve space for other live data.

The four addressed neighboring halos account for 8,912,896 B
of reads on the first input, of which 6,488,064 B are distinct
aligned source addresses. The calendar charges the difference
again instead of granting a free shared halo. It does not
model edge-specific padding at the map perimeter or simultaneous
working tiles. The map forecast uses a serial replicated
interior-tile model and is not a measured whole-layer latency.
Confirmation still needs the actual ports and finite-arithmetic
equivalence of the fused normalized values.

Reproduce with
`python3 scripts/sdxl_banked_reconstruction.py --output result.json`.
