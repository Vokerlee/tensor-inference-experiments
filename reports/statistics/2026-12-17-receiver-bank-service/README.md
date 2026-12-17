# Banked service for partial im2col and Winograd receivers

This study compares two hardware mappings of the same 3×3 convolution.
For each nonempty subset of a 2×2 output tile, it measures the time to
serve the requested sites under declared bank and arithmetic schedules.
It also compares the routes at an identical numerical receiver,
a residual addition followed by ReLU.

## Shared source and different demand order

For one requested coordinate along an axis, the union of input supports
of its three contributing Winograd planes is exactly the corresponding
three-point direct window. Cartesian products and unions extend the
identity to all site subsets. Both routes therefore read the same set of
raw values when each word is kept until its last use. The routes can
demand these words in different orders, which changes first output,
feasible staging budgets and completion time.

The first-use priority policy serves the released word with the earliest
operand index in each free bank slot. For any operand prefix, this
policy gives all eligible slots to unread words of that prefix.
Its completion count dominates every other policy at each prefix cut.
When the resulting reads pass the overwrite check, it reaches the
lower bound on fixed-order issue time under the declared independent
bank and ample staging assumptions. The audit checks 384 prefix
comparisons against exhaustive per-bank read-order enumeration on
small controls.

The primary replay varies ten channel counts, all 15 subsets, two row
pitches and three bank calendars, giving 900 route comparisons. Each
mode tests two orders, raster and interleaved-by-K for direct, raster and
first receiver for Winograd. Use K256, 128 FP32 output lanes, fixed
array latency of four ticks, an issue gap of one tick, a two-tick
downstream stage, and ready RHS weights. A modeled source write
contains 128 BF16 words or 256 bytes. The ring uses 512 rows per bank;
calendars compare 128 read/write banks with split service, 128 banks
with read/write arbitration and an every-other-tick writer, and 256
banks with alternating groups of 128 and shared ports. These are
declared controls for the previously described ring, and the model
does not identify the private physical address map or port design.

Store each required word once. Count raw staging with earliest reads
and latest feasible reads for a fixed preparation schedule. A backward
precedence calculation gives latest stage times for the same final
deadline and constructs a second witness. The raw retention cap is
checked for both witnesses. Schedules slower than the earliest
per order are not searched. For the shared separable path, input
and inverse intermediates have dedicated scratch, reported separately
from raw staging.

## Resource variants

The ideal transform profile spends no transform or cast ticks. A
second bound keeps transform free and charges one scalar cast slot
per input at a rate of 256 lanes/tick. The serial Winograd control
uses three adds for a transformed activation and eight per final output
lane, independently per requested plane or site. Its fast setting
prices transformations at 512 adds/tick. The alternative Winograd
implementation uses shared separable nodes, dedicated input-axis
stages and dedicated inverse-axis stages; it pipelines the second
input transform with the cast and the cast with the array. The cast
rate matches direct. Its explored add rates are 128 and 512 per stage
per tick. For the full 2×2 tile with one K fragment per plane, the
separable input work is 32 adds per input channel and the inverse
work is 24 adds per output lane. The add-rate labels do not imply
equal area between serial and pipelined hardware. Some transport and
FIFO costs between stages are outside the replay.

## Timing and capacity results

The table uses a 4096-word raw staging budget and compares the time of
the last requested output. First output is recorded separately from these
counts. Input and inverse scratch of the shared pipelines have their
own capacity in this table.

| Preparation | im2col earlier | Same time | Winograd earlier |
| --- | ---: | ---: | ---: |
| Free transforms and cast | 564 | 169 | 167 |
| Free transforms, charged cast | 564 | 169 | 167 |
| Serial Winograd, 512 adds/tick | 900 | 0 | 0 |
| Serial Winograd, 128 adds/tick | 900 | 0 | 0 |
| Shared Winograd pipeline, 512 adds/tick per stage | 874 | 12 | 14 |
| Shared Winograd pipeline, 128 adds/tick per stage | 900 | 0 | 0 |

With free transforms and cast, the issue-count winner reverses in
118 strict paired comparisons, 106 to direct and 12 to Winograd.
For 199 channels, pitch 24, split 128 banks, and the two upper sites,
Winograd issues 12 commands to direct's 14. The last outputs still
arrive at 98 and 89 ticks for Winograd and direct respectively.
In the shared 512-add pipeline the same case finishes at 103 and
90 ticks respectively. Both routes use the same raw source footprint.

An example in the other direction is the full tile, 200 channels,
pitch eight and alternating bank groups. With cast priced, direct
finishes at tick 63. Winograd finishes at tick 87 with serial input
and inverse preparation and tick 59 when preparation is separable
and pipelined. The first output of that direct schedule arrives at
39, while the pipeline's first result is at 50. The schedules therefore
differ in what they offer to a consumer that can start as soon as the
first site is ready. Both routes read 3,200 distinct raw words in this case.

The maximum separately observed scratch occupancy of the shared
pipeline was 1,280 scalar first-axis input intermediates and 384 FP32
inverse intermediates. Conservatively place both reported peaks in the
same arena as raw staging, using four bytes per intermediate and two
per raw word. At rate 512 and a combined 8 KiB budget, 10 Winograd
wins remain, alongside 12 ties and 878 im2col wins. This placement
sums the peaks and may be more conservative than their actual overlap.

Moving the preparation schedule backwards from the same deadline
also changes how much raw staging is needed. For example, with 256
channels and the upper pair in the free profile, pitch eight and
split 128 banks, the receiver-first Winograd witness uses 1,920
retained words in place of 2,688 while maintaining last output tick 56.
The capacity test admits only the compared schedules. Missing a
budget in both witnesses does not rule out a slower or different
legal schedule.

## Relative error on the common receiver

Use constructed dyadic patches with balanced, outlier and
cancellation patterns, eight independently constructed output
lanes, and a shared residual/ReLU receiver. The physical replay above
models a full N128 panel. The numerical study replays all 15 site
subsets and checks the same relative RMS criterion for both routes
on 450 cases at each bit width and tolerance. Weights are scaled
W8, activations are scaled A8 or A4, with nearest-even rounding and
FP32 ordered partial sums. A4 uses the same K256-capacity layout
in this experiment.

| Precision and RMS threshold | Both eligible | Only direct | Only Winograd | Neither |
| --- | ---: | ---: | ---: | ---: |
| A8/W8, 1/16 | 412 | 15 | 11 | 12 |
| A8/W8, 1/32 | 315 | 5 | 26 | 104 |
| A4/W8, 1/8 | 3 | 42 | 9 | 396 |
| A4/W8, 1/16 | 0 | 6 | 3 | 441 |

The serial and separable inverse use independently replayed FP32
addition orders and give identical receiver squared errors and
eligibility for all 2,700 reported bit-width, tolerance and subset
combinations. This is a result for these bounded constructed values.
For the 64-channel outlier pattern at the upper-right site, the
A8/W8 mismatch is approximately 7.09% with im2col and 4.51% with
Winograd. At the 1/16 receiver budget, only Winograd is eligible
even in the split-bank, pitch-eight modeled schedule where it
finishes at tick 30 and direct finishes at tick 19. The masks use
the known synthetic reference. Runtime deployment requires a
charged observation policy and a schedule for preserving fallback.

These results describe a single-tile service model and constructed
numerical cases. They make no chip timing, steady throughput, energy,
or end-to-end network claim. Native timing would require the target
bank-address map and full pipeline resource and traffic measurements.

Five [hosted runs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50003253448)
agree on the overlapping physical and numerical records. The
[manifest](index.json) binds the final capsule, every run log and
13 source files.
