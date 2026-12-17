# Sparse convolution issues and live result capacity

The experiment uses the [learned INT8 LTX convolution archive](../2026-12-02-ltx-encoded-convolution-controls)
and reuses the [banked convolution comparison](../2026-12-17-ltx-banked-lowering-schedule).
It evaluates 232 matched spatial regions from 45 convolutions, with 656 N128
output panels for each lowering. The capture records complete \(2\times4\times4\)
output regions. Each hardware-sized issue uses K256. The replay verifies the
packed activation code occupancy against the archived masks and takes the
frozen RHS block masks from the same operand records. Zero issue counts agree
with the original learned work ledger.

## Padding explains the skipped issues in this capture

The native capture report binds the sampled region positions, module padding,
and full input geometry to the operand ledger. In im2col, a lane is structurally
zero when its mapped input coordinate lies in the module's zero padding. In
Winograd, a structurally zero transformed lane requires all members of its
source support to be in padding. Temporal edge replication is already present
in the stored convolution input. The reconstruction of the static mask also
checks that the number of nonzero encoded lanes never exceeds the predicted
number of available lanes for that packet.

| Quantity | Implicit im2col | Spatial Winograd |
| --- | ---: | ---: |
| Dense N128 issues | 1,010,688 | 454,656 |
| Issues fully suppressed by static padding | 197,212 | 0 |
| Additional issues suppressed by observed all-zero activations | 0 | 0 |
| Issues remaining | 813,476 | 454,656 |
| Nonzero codes in the remaining issued K lanes | 201,834,537 | 109,808,971 |

Im2col drops 19.51% of the issues on these sampled regions. At the same K256
format with 256 input channels, the exact static issue fraction for an entire
stride-one \(3\times3\times3\) spatial frame drops from 30.56% on a \(4\times4\)
frame to 4.12% at \(32\times32\) and 1.04% at \(128\times128\). Temporal taps in
this comparison use already replicated input. The perimeter-to-area effect
explains why the sampled regional fraction should stay attached to the shapes
and sampling policy of this archive.

## Why this mask leaves the result capacity unchanged

The one-load model retains a partial result after any of its weight blocks
has been used, until its last required block has been consumed. The tested
order preserves the K-fragment order for each individual accumulator.
With a single active RHS block, immediate independent retirement and a fixed
block order, the exact peak follows from the records spanning the current
block, the sum of starts, the sum of finishes and the largest single-block
record. A pair of RHS blocks needed by every group proves the full live-state
lower bound independently of which block is loaded first.

Every archived panel has a pair of universally required blocks for both
lowerings. This fixes the peak at 16 KiB for 32 direct 512 B spatial records
or eight grouped direct records. With eight Winograd groups of 10 KiB each
it fixes the peak at 80 KiB. That Winograd representation reserves sixteen
FP32 plane vectors and four FP32 inverse destinations per group. These
byte bounds apply to those record representations and the one-load policy.
An inverse with incremental reconstruction, a spilled partial, or another
result representation changes the resident bytes. Data-dependent gating inside
a surviving issue is also a separate hardware action.

## Padding on the feeder and earlier capacity witnesses

The replay can synthesize padding before a bank access. It preserves write
timestamps and ring addresses for the surviving words, omits the physical
writes of padding, and extends a word's overwrite deadline if its next
logical replacement is omitted. Preparation compacts the all-padding packets.
All surviving words still have to meet their first-use deadline, and each bank
has a single read slot per modeled tick. The suite crosses aligned and rotated
layouts, shared and split read/write service, and two write pitches. Both modes
benefit from omitting a padded raw word even when its packet still has
non-padding dependencies.

Across 1,856 supplying calendars per lowering, bypassing padding makes all 110
previously infeasible shared-port cases feasible for each mode under the fixed
model. It advances the end of preparation in 1,042 im2col calendars and 178
Winograd calendars that were already feasible. No Winograd matrix issue is
removed. The port effect depends on the declared ring addresses and write
schedule for these windows.

To produce an early capacity witness, a fixed preprocessing rule finds two
geometrically possible common weight blocks, prioritizing packets whose
in-bounds words arrive earlier. It promotes one
already-required packet per group and block in the preparation order. At
runtime the witness is affirmative only after all sixteen packet and RHS
predicates are known to be nonzero. The original matrix issue order remains
the consumer of these same packets. The archived predicates affirm both
blocks in every checked panel.

| Metric across feasible calendars | im2col | Winograd |
| --- | ---: | ---: |
| Median advance of the witness inputs, modeled ticks | 681 | 1,356 |
| Advance with final ordered issue unchanged or earlier | 1,570 / 1,856 | 1,768 / 1,856 |
| Calendars with later final ordered issue | 286 | 88 |
| Median delay among those calendars, modeled ticks | 13 | 7 |
| Largest increase in live packed bytes | 4,160 | 4,160 |

The witness times refer to availability of the predicate inputs, followed
by a reduction and a capacity comparison on the controller. The packed-byte
peak includes the reordered packets waiting for their normal position.
This is a way to reject an undersized no-reload allocation early.
An unconfirmed witness leaves the allocation question open. End-to-end
service still includes weight loads, result retirement and the graph
continuation. Actual device time and energy remain unmeasured.

## Verification

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49958133539)
checks 4,855 legal order cases against literal allocation and deallocation
and 144 small packed-padding cases against an exhaustive tap enumeration.
It joins 1,312 learned panel/lowering pairs and replays 464 region/lowering
records with eight modeled bank configurations each. Independent backwards
and forwards bank solvers check feasible calendars and overload witnesses.
The [archive index](index.json) binds 104 source objects and all four hosted
runs. Their overlapping results agree exactly.
