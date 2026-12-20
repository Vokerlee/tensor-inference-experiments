# ConvNeXt retention before backward order is known

The [overlapping-cohort replay](../2026-12-20-convnext-overlapping-retention/README.md)
selected a placement separately for each backward release pattern. The forward
phases have already stored both sets of activations when this order becomes
known in the model. This audit asks which architecture choices still pay off
when one placement must serve every admitted release pattern.

For each forward arrival order and port profile, intersect the archived menus
for FIFO and LIFO backward, each with a second gradient release lag of 0 or
512 ticks. A common plan has identical cohort placements, caps, packed spills
and dispatch policy across all four cases. The scheduler still uses actual
readiness during replay. Compare against the fastest backing-only control
selected separately for each release pattern. Require the candidate to meet
all twelve forward and gradient endpoints of that case. Among feasible plans,
minimize the worst completion time and use total completion time as a tie
break. There are 33 common plans per profile. No relocation after the release
is included.

| DMA B/tick | Result / move B/tick | Backing, order given | Best with order given, FIFO / LIFO | Best committed, worst case |
| ---: | --- | ---: | ---: | ---: |
| 4 | 256 / 16 | 50,726 | 27,844 / 27,844 | 27,844 |
| 4 | 32 / 64 | 60,521 | 58,135 / 57,956 | 58,135 |
| 16 | 256 / 16 | 26,748 | 26,748 / 26,748 | 26,748 |
| 16 | 32 / 64 | 53,004 | 53,004 / 53,004 | 53,004 |

Times are model ticks. Both source arrival orders give the same numbers.
A single placement moving raw overflow from both cohorts to the result SRAM
preserves the wide-port gain. With narrow result service and slow DMA, the
common placement moves overflow from the *first forward* cohort to result
SRAM and keeps the second packed. It meets every backing deadline and
improves completion by 2,386 ticks in all four cases. Knowing the backward
order in advance can save a further 179 ticks for LIFO in this menu.
At DMA 16 B/tick one raw backing plan matches the best order-specific
plans. The architecture choice is unchanged by requiring a commitment
before the order is known.

This is a robustness check for the same two archived operands, exact
representations, finite placement menu and declared ports. It supplies
no independent model validation. The packed footprints remain archive
inputs. The menu does not cover arbitrary cohorts, release times, or paid
migration.

## Reproduction

Run `python3 scripts/check_convnext_order_commitment.py --output /tmp/result.json`
from the repository root. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50674792144)
used [snapshot/convnext-order-commitment-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/convnext-order-commitment-20261220)
and produced the [selection and trace digests](result.json).
