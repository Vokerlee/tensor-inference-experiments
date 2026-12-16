# Convolution source service under circular address reuse

Both lowerings consume the same two adjacent (2\times2) output
tiles of a dense valid stride-one (3\times3) convolution. The
logical source region has 24 positions, with two tested row
pitches. Implicit im2col packs across filter taps and channel
words. Winograd F(2,3) requests each input transform plane in
order. A source word may be read once and retained up to its
last use, with bypass for delivery at last use. Both paths use
the same physical source layout, write traffic and retained
word budget. The matrix feeder has eight channel words per
full issue, with a choice of one- or two-tick issue spacing.
The clock and word units are abstract.

The source is written continuously in raster order, with
eight words in an input packet. The frozen protocol varies
packet spacing, bank mapping, write-port sharing and circular
depth. There are sixteen banks. With aligned storage, all
packets occupy the same eight banks. Alternating storage uses
the two bank groups on alternate packets. Depth is the number
of row positions before the address wraps. A word is readable
starting the tick after its producer write and remains
readable until its row in the same bank is overwritten.
Both layouts have even depth, so the bank group is preserved
across one full wrap. Writes continue beyond the selected
region and exercise circular address reuse. These layouts
are abstract controls for an unspecified physical bank map.

For each fixed issue cadence we find the earliest launch and
every strict decrease in minimum cache peak at a later launch.
Assign reads in decreasing release order, taking the latest
free slot before first use and overwrite. If the chosen slot is occupied in a feasible matching, the
displaced job has an equal or earlier release and can use the
slot vacated by the current job. If it is free, the move only
delays an arrival. Consequently
the greedy choice minimizes cumulative arrivals and, with
fixed last uses, minimizes peak retention. Once launch reaches
the last overwrite, read deadlines stop changing and the
peak cannot fall at a later launch. The independent replayer
generates live address epochs from physical writes and solves
the scheduling problem in reversed time by earliest deadline.
It also checks paired results at equal budgets and verifies
that increasing depth cannot worsen a normalized optimum.

## Results

The [expanded hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49836463289)
independently checked 154,680 launch candidates and 718 frontier points
across 768 source profiles and 192 paired settings. Unbounded
retention gives 42 earlier im2col finishes and 126 earlier Winograd
finishes. In the remaining 24 settings both paths starve because
continuous aligned writes occupy every relevant shared bank.
At 32, 64 and 128 retained words, the numbers of feasible settings
are 42, 84 and 126. Every winning path agrees with the matrix
issue count ranking in this sample. The 512 depth checks give
the expected weak improvement in normalized finishes. None of
the three coarse budgets changes feasibility between the shallow
and deep endpoints. Peak retention reveals a stronger effect.

For 16 channel words, row pitch 32, alternate bank groups, one
write packet per tick and shared ports, the two lowerings read
the same 384 distinct words. Direct uses 144 matrix packets and
Winograd uses 64. At one issue per tick the best cache and finish
pairs are as follows. Finish is the last source issue in ticks
relative to the first write of the region.

| Depth | im2col finish | im2col peak (expiry lower bound) | Winograd finish | Winograd peak (expiry lower bound) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 289 | 256 (256) | 237 | 288 (288) |
| 64 | 289 | 240 (208) | 237 | 240 (208) |
| 256 | 289 | 160 (0) | 237 | 160 (0) |

The expiry lower bound counts words that must be retained because
their last use is after the source address expires. At depth 32
and unit issue spacing, Winograd needs 32 more retained words
despite producing its last issue 52 ticks earlier. A 256-word
cache would admit only direct at that spacing. The same saved
frontier admits Winograd at two-tick spacing, with peak 256 and
last issue 276. The case demonstrates why cadence and retained
capacity enter the choice together. At low channel width (two
channel words, other settings held constant at depth 32), the
direct path uses 24 issues against 32 and finishes at tick 42
against 49. Both read 48 distinct words.

The experiment models a finite source cohort with a continuing
writer, one read per word and a specified reuse policy. The cache
has ideal delivery and bypass in this accounting. Activation and
weight transforms, matrix execution, partial output service,
global inter-cohort scheduling, numerical inaccuracy and physical
energy are outside the measured source stage. The first
[hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49836056210)
audited the narrower grid. The [archive index](index.json) binds
the expanded run to its frozen source, retained traces and logs.
