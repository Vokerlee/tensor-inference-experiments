# Exact BF16 recovery using prepared convolution packets

The [source reveal study](../2026-12-17-ltx-source-reveal) retained
original BF16 words for a late exact consumer. This replay tests
whether prepared narrow packets can carry some of that exact
information. It uses seven captured source regions from four
LTX convolution operators. The reader requests the left or
right half of a source patch and must recover every original BF16
word in that half. This is a diagnostic reader.

The predictors use the archived implicit im2col and spatial
Winograd packet geometries, with a symmetric power-of-two INT8
control. For im2col the predictor is the decoded value at the
first geometric occurrence of the word. For Winograd it is the
inverse of a covering tile's decoded *input* planes, before
weight multiplication. Its selected inverse row uses up to nine
scaled packet values. These INT8 predictions are recipe controls
on the frozen activations. No claim is made that their codes or
outputs equal those of the original linear INT8 run.

An independent frame holds raw words or sign, fraction and
max-relative exponent deltas with literal exponent escapes.
A conditional frame preserves signed-zero identity by encoding
differences in the ordered BF16 word index. Each group is decoded
and checked against all 16 original words. Escaped words carry the
original literal and bypass the predictor. The offset directory
is included. Addressing for the projected-lane control describes
its selected values and scale bytes, with gathering and an index
for those values still to be charged.

## What packet residence is worth

The first region of call 1 contains 294,912 B of raw BF16.
The best independent frame in this study uses 240,232 B.

| Route | Compensation with the referenced packets already resident | Compensation plus all required full packets | Minimum with a fixed price for each newly retained full packet |
| --- | ---: | ---: | ---: |
| Implicit im2col | 103,292 B | 253,052 B | 215,912 B |
| Spatial Winograd | 208,146 B | 299,666 B | 240,232 B |

The last column solves an exact selection problem. Each
conditional group can save correction bytes and may require
several packets. It pays 260 B for a newly retained packet once,
even if several groups borrow it. A maximum-weight closure
chooses the groups and packets that maximize the net saving.
Before solving the cut, eliminate a packet and the groups that
use it if their total remaining benefit cannot exceed its
price. This preserves an optimum because removing such groups
loses at most the price of the packet that is avoided.

Cold selection reduces bytes in six of seven im2col regions and
in none of the seven Winograd regions. It may keep some groups
independently even when every group's conditional frame is
smaller. With inherited packet lifetimes, allowing additional
packet retention improves eight of the 28 mode and order
comparisons over the corresponding resident-only choices.
The availability check uses the archived aligned split-port
acceptance clocks and requires each borrowed packet to be
prepared and still live 256 ticks after the final raw read.
The minimum is the incremental backup cost at that cut. It
does not imply a lower peak in the earlier shared source pool.

## Retained bytes and read transactions can move in opposite directions

On the left-half query for call 1, using 64 B transactions, the
independent frame touches 121,856 B. With resident im2col packets
the conditional correction touches 53,056 B and the predictor
touches 75,520 B, for 128,576 B total. The resident Winograd
version touches 106,112 B of correction and 36,416 B of predictor
data, for 142,528 B total. The two components use separate
aligned address ranges. Decoder computation and dependency
ordering are outside these geometric transfer counts.

Across 168 left/right and 64/256 B comparisons for the
all-borrowable and two resident-only policies, none reduces
total transaction bytes versus the independent frame. Escape
bypass removes scalar predictor requests but leaves the number
of touched predictor beats unchanged in this sample. The
exact storage-optimal packet purchase is a separate calculation
and is not optimized for those query transfers. A future decoder
could change the beat cost by changing the physical placement
or link for the predictor data.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50143363039)
checked 197 codec, inverse and selection controls. The
[archive index](index.json) binds the results and three completed
logs to 24 frozen source or input files. The archive verifies the
same independent and conditional frame byte counts with eager
and escape-aware predictor accesses. These are storage and
address-set results. Device latency, energy and end-to-end
accuracy were outside this experiment.
