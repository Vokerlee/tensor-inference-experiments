# Does an early Conv2 prefix beat preparing its inputs?

The [GroupNorm dependency audit](../2026-12-20-sdxl-groupnorm-k-dependency/README.md)
found a prefix of one or nine K128 blocks after sixteen of the
32 groups are ready. This experiment schedules the remaining
producer work and the prefix on the same matrix. It asks whether
executing the prefix is better than moving only early preparation
ahead of the spatial barrier.

## Matched cut

The operands and shapes follow the archived SDXL K512/N256
residual block. The first 128 channels of Conv1 have been
produced and their spatial statistics are ready before the cut.
The last two interior producer tiles for the other 128 channels
still require service. Earlier spatial contributions are
common prehistory. The two remaining producer tiles reread and
prepare their exact Conv1 input; all candidates pay this same
read. They run the entire remaining Conv1 panel, store it and
update the second set of normalization groups. The larger SDXL
map and the detailed timing of its earlier stages are outside
this cut. The selected Conv2 tile has a common original
shortcut input and must finish through its add, scale and store.

Each candidate uses ascending-K BF16 issue and FP32 continuations
for its fixed order. The two K orders are separate physical
mappings. No candidate exchanges their floating-point addition
orders during the run. The same 256 B/tick argument and result
ports, 2 MiB capacities and single array apply throughout.
DMA is tested at 32, 128 and 256 B/tick. The calendar charges
aligned backing reads, NCHW layout, normalization and SiLU,
buffered LHS, RHS transfer and programming, FP32
feedback, conversion to BF16, and the complete shortcut.
The code checks all issue rows, checks the exclusive resources
and precedence, and reproduces the previous tile completion
digest with splitting disabled.

## Frozen menu

- **Barrier:** wait before reading and preparing the first
  group of Conv2 operands.
- **Prefetch:** move its raw read and staging ahead of the
  barrier; apply normalization and SiLU after the barrier.
- **Normalize:** also prepare the numerically ready first
  group before the barrier. No Conv2 matrix issue starts
  before the second spatial statistics are ready.
- **Prefix:** put one or all currently eligible K blocks of
  one N128 Conv2 panel before the last producer tile, either
  before both tail tiles or between them. Park 512 KiB of
  FP32 partials locally, or charge a separate read, backing
  write, backing read and local restore for that state.
  Resume at the next K block with the original order.

Every path can stage ready LHS and RHS before a post-barrier
issue when the two LHS stages or single RHS slot are available.
Both late shortcut orderings, two positions for a fixed early
shortcut, and three dispatch priorities compete under the same
port budgets. The expanded comparison also allows the late
shortcut's raw argument to stage as soon as the last producer
frees its input slot. Each tail Conv1 releases its result slot
only after its stats update and backing write. An early
shortcut has its own persistent BF16 result reservation until
the exact join. The working-slot bounds
reserve one scoped Conv1 source tile, both Conv2 channel panels,
and the common weight and LHS stages. The exact source words
remain in backing; no new model weights or activations are
introduced.

The result is a model of the tail schedule over a single array
and known readiness cut. The archived operator order specifies
neither native issue events nor when a driver can expose the
partial group statistics. No full-image time is derived.

## Results

The strengthened comparison permits early shortcut computation
but none of those candidates wins its group. All times are model
ticks from the same prehistory.

| K order | DMA B/tick | Wait then load | Prefetch raw | Prepare early | Best early K prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Channel outer | 32 | 761,408 | 744,000 | 744,000 | 717,968 |
| Channel outer | 128 | 593,648 | 580,416 | 580,416 | 549,848 |
| Channel outer | 256 | 568,424 | 559,196 | 555,728 | 526,936 |
| Spatial outer | 32 | 761,408 | 744,000 | 744,000 | 742,976 |
| Spatial outer | 128 | 593,648 | 582,616 | 582,616 | 582,616 |
| Spatial outer | 256 | 568,424 | 569,700 | 559,704 | 559,704 |

In the channel-outer order, the winning nine-block prefix is
between the two producer tiles and holds 512 KiB of exact FP32
state in the result arena. The peak provision stays within the
same 2 MiB limit. It saves 26,032–30,568 ticks (3.50–5.27%) against
the best preparation-only calendar at the same DMA rate. The
resource service totals agree with that control on all five
active resources. The improvement is a scheduling effect.
At 32 B/tick, prefetch and the early contraction move the second stats
from tick 492,496 to 500,256, yet finish the cut earlier. At 128 and
256 B/tick they preserve the second-statistic time. The best
channel-outer backing variant gives 741,904 ticks at 32 B/tick,
still below 744,000 for the preparation-only match. This leaves
only 2,096 ticks of margin after the explicit round trip.

The spatial-outer schedule can execute one block in the same
opening. At 32 B/tick it saves 1,024 ticks with residence, while
spilling loses. At the two wider rates, the best prefix and the
strongest preparation-only schedule tie. This is a result about
the available prefix, not superiority of a different floating-point
order. Within the channel-outer mapping, restricting the early
contraction to one block also reduces the respective gains to
1,024, 4,096 and 2,304 ticks. That comparison keeps the K order
fixed.

These cases support a static decision: exploit the readiness
of whole groups only when enough consecutive terms of the
unchanged K order are available and the FP32 continuation has
a priced landing. Transfer to a full layer requires bounding
how often this tail overlap occurs and when retaining this state
would consume a reservation needed elsewhere. The result gives
no native numerical or device time comparison between the two
K permutations.

## Reproduction

[The first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50569269317)
checks partial continuation and preparation. [The stronger shortcut
and result-slot comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50569440629)
produced [result.json](result.json) from the
[input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sdxl-groupnorm-prefix-calendar-20261220).

```sh
python3 scripts/sdxl_groupnorm_prefix_calendar.py --output /tmp/sdxl-groupnorm-prefix-calendar.json
```
