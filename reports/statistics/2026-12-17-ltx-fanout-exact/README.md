# Exact fanout after an approximate commitment

This diagnostic adds an exact second consumer to the paired-result
cut in the [LTX fallback experiment](../2026-12-17-ltx-pair-backing).
The first consumer keeps its original RMSNorm contrast tolerance.
The later consumer reads the original explicit-tree FP32 words from
either all panels or one designated N128 channel panel at both sites.
In each one-panel comparison the requested panel is identical. The
selector can be known at the first consumer or revealed just before
the second. This extra branch is part of the diagnostic and is separate
from the native model graph.

The replay preserves all 20 captured producer records and both
im2col and Winograd accuracy results. The copied or promoted packet
serves the early consumer while an exact reservation serves the later
branch. A successful narrow decision can keep ordinary wide panels,
fused panels with exact correction tags, or the pre-inverse values
needed to replay the original arithmetic. The replay rejects a backing
choice at preflight when its worst legal demand misses the late slot.
Such a case uses the ordinary wide path. The earlier guard uses the
same previous scheduler, with a separate reserved recovery stage for
the late reader.

## The number of panels read and the number held

The exact consumer reads a single panel per pair in both one-panel
cases. When the panel is unknown, the ordinary wide backup holds all
potentially requested panels until the reveal. For fused INT8 at
relative RMS 1/64, with a 2,048 B/tick auxiliary link, 32 panel ticks
between consumers and a one-tick notice, ordinary wide backing has
these post-first-consumer costs for either convolution mode.

| Exact consumer | Peak retained bytes | Aggregate byte-ticks |
| --- | ---: | ---: |
| One known panel | 16,384 | 125,829,120 |
| One panel, revealed late | 131,072 | 438,190,080 |
| Full pair | 131,072 | 440,401,920 |

The late one-panel case has the same peak as keeping the full exact
pair and almost the same byte-time. The actual demand is only 1,024 B
per pair. The table counts the exact state that remains after the
first consumer has already taken its result. There are 614 im2col and
604 Winograd early narrow commitments under these same profiles.

## Timing the late recovery

On-demand recovery evaluates just the requested panels. Eager recovery
uses the post-commit slot to produce exact wide words for every possible
requested panel. It pays the original backing and destination overlap
until this materialization finishes. With a one-tick late notice and
2,048 B/tick, demand-driven inverse replay must use ordinary wide
backing. The eager Winograd INT8 schedule can retain inverse inputs
through the first trial in 65 regions. That variant admits 471 narrow
pairs at the early receiver and produces 267,264 wide bytes that the
late selector never reads. For an architecture that can stream recovered
FP32 directly to the consumer, dispensing with the local wide write
reduces the needed recovery slot. The common output transfer remains
part of the receiver's interface contract.

With a two-tick notice at 2,048 B/tick, this last change makes
Winograd replay legal in all 105 regions, compared with zero for
replay through an extra wide write. It yields 392 early narrow pairs
and 802,816 B of late recovery traffic. Preflight with ordinary wide
backing instead yields 604 narrow pairs in this profile. Streaming
therefore opens a feasible backing option whose earlier scheduling
cost can still reduce the number of approximate commitments.

All byte-time figures refer to the modeled ownership intervals. Reported
peak bounds include the late exact backing and separately check that the
early scratch, early output reserve, and producer work state fit with it
in the declared 2 MiB result space. The additional exact recovery stage
uses its own slots, so a real implementation that shares that engine
with the first guard needs a combined resource schedule. No measured
device time, energy or full-model accuracy follows from the replay.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50130479968)
checks 14 controls and 1,296 route, format and service profiles. The
three snapshots agree on 864 overlapping result groups. The replay
checks every panel escape sum against the earlier pair count and all
early numerical and fallback metadata against the preceding
explicit-tree experiment. The [index](index.json) binds the frozen
source, successful logs and matched archive.
