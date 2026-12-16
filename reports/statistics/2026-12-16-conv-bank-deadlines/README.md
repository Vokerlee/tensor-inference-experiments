# Bank deadlines for matched hardware convolution

The experiment compares packed implicit im2col and spatial Winograd
F(2,3) on the same dense, valid 3×3 convolution. Four direct output
positions and a Winograd tile cover the same region. The modeled input is
a 6×6 or 8×8 source patch with 64, 128, 256, 512 or 1024 channels.
The array reduction width is 128 or 256. The source stream and
representation are shared across both widths. An abstract bank bundle
serves one word of 32 source channels per read. Eight such bundles are
a modeled topology. The bank map is either channel-aligned or
spatially rotated. Row-major writes obey one write per bank per slot.
The port controls allow either one read or write, or one of each.

Each path has a fixed issue stream with gap one or two. A direct
issue requests its packed window slice. A Winograd issue requests the
source support of its coordinate. Each source word is read once and can
remain in the source cache through its last use. For each fixed trace,
we solve for the earliest no-stall start, then minimize retained
source words at every timestamp. By using a latest feasible read per
bank, we maximize the number of reads that can fit in any suffix.
This minimizes the number already read at each cut. The verifier
uses the opposite scheduling direction: earliest deadline first in
the suffix. It reconstructs the source mapping and dependencies,
checks reads against port and release constraints, and proves that
starting one slot earlier fails. It checks every suffix cut for the
small controls and selected cuts in the remaining cases.

## Results

| Quantity, minimized | im2col lower | Tie | Winograd lower |
| --- | ---: | ---: | ---: |
| Number of issue requests | 16 | 0 | 144 |
| Earliest no-stall startup | 153 | 3 | 4 |
| Last source request time at that startup | 16 | 0 | 144 |
| Peak retained source words | 0 | 159 | 1 |

All paired schedules read the same set of source words. The ranking of
the last source request followed the number of requests in this grid.
The bank layout still substantially changes the startup bill. For the
6×6 input, 64 channels, K128, one shared port and gap one, rotating
the bank assignment changes startup from 41 to 13 slots for direct
im2col and from 42 to 17 for Winograd. Their last source requests move
from 120 and 105 to 92 and 80. The issue counts remain 80 and 64.
Both keep a peak of 28 source words under either layout. One
counterexample to equal retention is the same rotated layout at K256:
direct keeps 29 words versus Winograd's 28, while its last request
is at 62 versus 80. These are explicit finite schedules.

The model allows a delivered word to bypass retention on its last use.
Cache ports, prepared activation staging, transforms, weights,
partial-sum/return service, output accuracy and energy need separate
accounting. A no-stall stream with an earliest start is one scheduling
objective. Arbitrary issue delays or reordered tiles are outside that
optimization. A bank bundle and a slot here are abstractions.
The results give an exact source-read constraint for this topology
and fixed trace.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49711716049)
audited 320 schedules and 5,150 per-case suffix cuts across all
active banks. It rejected three corrupted witnesses. The full
read schedules and audit are in the [indexed archive](index.json).
