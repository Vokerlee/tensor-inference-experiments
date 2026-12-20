# A shared spatial fence limits how early Conv2 prefixes can repeat

The [one-output tail comparison](../2026-12-20-sdxl-groupnorm-prefix-calendar/README.md)
found a useful nine-K128 prefix when one FP32 output panel remains
resident. This study emits **two complete output tiles** after a
shared fence and compares either two or four remaining producer
tiles. It tests whether a second early prefix compounds the gain
when its exact state must coexist with the first. The separate
[map-wide storage allocation](../2026-12-20-sdxl-barrier-allocation/README.md)
supplies the capacity scale and a reference workload magnitude.

## Frozen comparison

The first 16 GroupNorm groups are ready at the beginning of the cut.
All outstanding producer tiles for the other groups must complete
their spatial updates before the common root. Each output tile
uses the channel-outer K order and the full exact shortcut.
The scheduled work of the system, logical BF16 accumulation order,
physical operand traffic and resource prices follow the one-output
control. All candidates use the same two operand preparation slots,
one shared matrix and the same result capacities. Each post-fence
output tile returns its output and completes its store before reusing
the working arenas for another tile. The fixed output order consumes
a resident prefix before restoring any backed prefix.

The control can prepare either, both or neither group-zero input
tile ahead of the common root. It receives the same shortcut ordering
and can also execute a shortcut before the final producer tile.
The one-prefix schedule starts one contraction before the last
producer tile. The two-prefix schedule uses two distinct producer
gaps. It retains a first exact FP32 panel locally or spills both
prefixes. With one resident prefix, a second would violate the
conservative result-slot budget during output; the second prefix
therefore uses paid backing. The spilled checkpoint is drained
before its temporary result slot is available to the next producer.
This is a fixed, conservative reservation scheme, not a proof of
the smallest possible result allocation. The enlarged producer
window changes service and timing while keeping the consumer count
and original data identical within each comparison.

The competing calendars share 32, 128 and 256 B/tick DMA
profiles. They include the same NCHW preparation, weight service,
FP32 state, late reads, and shortcut work. A late shortcut runs
before or after the consumer; the earlier version retains its
exact BF16 result until the join. The calendar audits the
precedence and port occupancy and verifies identical physical
matrix issue counts. The extra backing copies are explicitly
charged. Two prefixes are expected to require enough producer
slack and exact-result storage. Their benefit need not be twice
the one-prefix margin.

The total SDXL map has 256 interior-tile equivalents. Divide
the global bytes left after persistent shortcut reservation by
the state of one exact N128 panel, plus a donated local panel,
to bound simultaneous early checkpoints without any backing.
This is an optimistic capacity opportunity, not a claim about
which checkpoints can meet their timing. In the archived GRN
counterpart, a cross-channel mean of spatial norms controls
all normalized channels. A ready slice of source values there
does not by itself release FC2 precision operands. The archived
early projection requires the separately certified algebraic
rewrite and is outside this exact partial-readiness rule.

## Address reuse control

For the additional two-resident candidate, compact the BF16
outputs into the retiring FP32 panel's addresses in ascending
batch order. The calendar explicitly orders the BF16 writes.
For every batch the end of its compact destination is at or
before the first FP32 word of the following unread batch.
After the final write only the compact half-size output
reservation remains. This allows both 512 KiB continuations
to coexist with the modeled working data. The peak provision
is 1,966,080 B inside the same 2 MiB result arena. The older
uncompacted provision was 1,703,936 B with one resident
continuation. The two-resident candidate does not also carry a
precomputed shortcut before the fence. Static controls also
receive the compact output option. The resource ledger still
charges the original BF16 write and later read. The check
covers addresses and the common exclusive port. It assumes
the device can use the specified addresses for in-place
narrowing.

## Results

All columns are model ticks for the entire compared window,
including both exact output tiles. The previous single-prefix
result is preserved at 32 B/tick, saving 26,032 ticks with one
prefix relative to the strongest matched preparation-only plan.

| Producer tail tiles | DMA B/tick | Preparation only | One resident | Two with one spill | Two resident, compact |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 32 | 1,004,640 | 978,608 | 1,013,152 | 979,536 |
| 2 | 128 | 782,528 | 747,864 | 745,440 | 736,144 |
| 2 | 256 | 742,872 | 714,072 | 706,776 | 699,936 |
| 4 | 32 | 1,495,072 | 1,469,040 | 1,506,288 | 1,470,192 |
| 4 | 128 | 1,166,976 | 1,132,312 | 1,134,240 | 1,124,944 |
| 4 | 256 | 1,109,656 | 1,080,856 | 1,075,864 | 1,069,024 |

At 32 B/tick, compaction converts the two-prefix slowdown against
preparation into a speedup, while one resident prefix still
finishes first. For the two-producer case, the second stats are
ready at 499,568 in the preparation control, 507,328 with one
prefix and 541,024 with two resident prefixes. The added
producer delay consumes the otherwise useful advance. At 128 and
256 B/tick, the two resident prefixes win on both producer-tail
lengths. The best two-prefix schedule never doubles the one-prefix
benefit in the tested controls.

On the full traced shape, 32 MiB retained for the shortcut leaves
at most 64 early output panels in global memory, or 68 even if
the entire local 2 MiB result arena is donated to checkpoints.
A device also needs some of that arena for working results.
This bounds point-in-time map coverage, not the elapsed-time
effect of a different whole-layer schedule. With a fixed
common fence, the saved time from one eligible window cannot
be multiplied by 256. The GRN control has an available source
prefix before the shared reciprocal, yet the exact normalized
FC2 input remains gated. The SDXL readiness rule therefore
does not transfer to that input without a different algebraic
or numerical contract.

## Reproduction

[The initial backing comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50569954462)
and [the compact comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50570118229)
establish the candidate schedules. The final replay adds the
address check, conservative map capacity ceiling and archived
GRN control in [run 50570248117](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50570248117). Its [input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sdxl-groupnorm-prefix-window-20261220)
produces [result.json](result.json).

```sh
python3 scripts/sdxl_groupnorm_prefix_window.py --output /tmp/sdxl-groupnorm-prefix-window.json
```
