# Does demand on backing DMA restore a ConvNeXt bridge advantage?

The [matched service comparison](../2026-12-20-bridge-dma-tradeoff/README.md)
had a 16 B/tick bridge losing to an increase in backing DMA from 4
to 20 B/tick. It allowed background clients at the two SRAM ports
and left the DMA service available to the foreground. This check
adds a background DMA client and asks whether the original bridge
is justified even though the same bandwidth increment can go to DMA.

Protect the previous first-gradient deadlines. Preserve the two
staggered 138-tick SRAM clients and their grant contracts. Place
a third periodic client on DMA only. It submits eight equal-sized
packets with the same releases on the two architectures. Its
phase relative to the result client is either aligned or offset
by half a period. Compare the same eight phase steps of the SRAM
clients, giving 16 cases for each byte budget. Each request must
start within 128 ticks and finish by its next period boundary.
Each takes its byte count divided by the appropriate DMA width,
rounded up. The largest tested request of 4,096 bytes occupies
1,024 of 1,108 ticks on the 4 B/tick link and 205 ticks on the
20 B/tick link. In total this injects 32,768 background bytes,
against 30,720 bytes for the winning raw activation stores and
reloads. These are isolated DMA requests, with no added
SRAM occupancy beyond the separate SRAM clients.

Allow immediate request priority or fixed grants with the
original independent or paired SRAM reservations and an early,
middle or late offset for DMA. Choose one layout and grant rule
across phases. The bridge witness uses no backing DMA in this
cut. Rebuild all 64 backing or packed layouts at 20 B/tick
and keep the same three native dispatch orderings, representation,
exact operation bytes and storage requirements. Check each
retimed data dependency, exclusive resource use, operand lease,
and background start and completion. Packets may finish after the
foreground output, subject to their own original deadlines.

A request whose duration exceeds its latest permitted start
offset occupies a common interval in every legal placement.
Retiming only those forced intervals against each plan's fixed
resource order bounds its earliest foreground completion from
below. The screen ignores all SRAM background and the remaining
DMA contention. It can prune an already dominated plan, but
cannot alone certify a practical advantage for the bridge.

## Completion with the original first-gradient contract

| Background bytes per request | DMA ticks per request at 20 B/tick | Bridge worst final tick | Backing worst final tick | Backing lead in the closest phase |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 8,683 | 7,473 | 884 |
| 1,024 | 52 | 8,683 | 7,473 | 874 |
| 2,048 | 103 | 8,683 | 7,610 | 808 |
| 3,072 | 154 | 8,683 | 7,799 | 644 |
| 4,096 | 205 | 8,683 | 8,190 | 216 |

The wider DMA completes the full cut sooner in all 16 cases for
each packet size. The best backing plan remains raw interleaved
K-major, relayed handoff, two ingress slots and immediate request
priority. At 4,096 bytes it still meets the original first-gradient
contract. It produces that gradient later than the bridge in seven
phases by up to 409 ticks. The worst first-gradient times are
5,967 for this fastest backing plan and 5,774 for the bridge.
This separates the final completion objective from the early
consumer's objective.

## Completion with a tighter shared first-gradient deadline

Set a single deadline of 5,774 ticks, the worst first-gradient
time attained by the bridge, and reselect the wider-DMA schedule
across the same phases. The bridge meets this deadline in every
case. It represents a conditional workload objective, rather than a
measured deadline of an external gradient reader.

| Background bytes per request | Bridge worst final tick | Backing worst final tick | Backing worst first-gradient tick |
| ---: | ---: | ---: | ---: |
| 3,072 | 8,683 | 7,799 | 5,625 |
| 4,096 | 8,683 | 8,704 | 5,660 |

The ranking changes for the highest tested demand and the tighter
deadline. The best backing layout stores the suffix rather than
interleaving the backed packets. It meets the first-gradient
deadline with 114 ticks to spare, but gives up 21 worst-phase final
ticks to the bridge. In some phases the backing plan still finishes
earlier. This small, objective-dependent reversal is a counterexample
to a blanket preference for adding DMA service. It does not justify
adding a bridge for the tested workload without an external reason to
protect the first gradient and evaluate worst-phase completion.

The forced-interval lower bound with 4,096-byte requests is 7,052
ticks for the wider-DMA family. This leaves an unresolved gap to
both feasible witnesses. The rank comparison is over the declared
placement, native ordering and service policies. It does not rule
out more flexible, hybrid arbitration or a different layout.
There is one ConvNeXt cut, synthetic background demand, no device
timing, and no estimate of the cost of either hardware addition.

## Reproduction

Run `python3 scripts/bridge_dma_contention.py --bytes 4096 --output result.json`.
Repeat with 0, 1,024, 2,048 and 3,072 bytes. The
[background sweep](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50628805335)
uses `snapshot/bridge-dma-contention-20261220`. Add
`--bridge-first-deadline` for the
[deadline-specific replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50629039879)
at 3,072 and 4,096 bytes. That run uses
`snapshot/bridge-dma-first-deadline-20261220`.
