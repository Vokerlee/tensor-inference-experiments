# Which state should cross a normalization barrier?

Revisit the [decoder storage trace](../2026-12-01-decoder-source-consumers/README.md)
used in the [terminal observation test](../2026-12-25-trained-rgb/README.md).
The output of a generator is constrained by its input. The archived latent
has 4 × 128 × 128 entries, only 128 KiB if represented in BF16. Retaining
that description and running the decoder again is a legal alternative
when time and working space permit it. The terminal test alone cannot
imply a multi-MiB information requirement for every full inference.

This check asks a narrower question. Take the last two constant-width
residual blocks and the final convolution. Allow a compiler to regenerate
any intermediate vector from the beginning of that segment. How much work
does it have to restore if only complete site vectors cross each barrier?

## Trace and model

The [verifier](https://github.com/Vokerlee/tensor-inference-experiments/blob/1b3eeaaa18f27b81ba46834204fff24cee391251/scripts/check_barrier_regeneration.py)
checks events 143–163, kernel geometry, group counts, BF16 outputs and
storage paths. The two additions read storages 234 and 250 respectively.
Input 234 is the 256 MiB segment source. It is not the latent. Retrieving
one source vector counts as a read, irrespective of how it was produced.

All five rounds require a full output plane. A full normalization summary
is available before the next round starts. Freeze past summaries, so a
regenerated vector only needs a local 3 × 3 neighborhood and any skip
operand. Do not retain partial sums, coded combinations or separate
channel groups. Each barrier permits 64 MiB of persistent records, equal
to 512² sites at 128 BF16 channels. Counts exclude the initial common
source scan, the summaries themselves and within-round workspace. No
claim is made that these additional resources fit the same 64 MiB.
Only the four intermediate dense layers enter the MAC and site columns.
The last RGB convolution is common and evaluated once everywhere.

## Prediction and direct check

Number the segment source 0 and the five outputs 1 through 5. On entering
successive rounds retain a corner square at depths 0, 1, 2, **2**, 4.
A unit-radius dependency erodes the protected corner by one row and one
column per earlier layer. In round four the skip independently demands
every vector at depth two. Storing only depth three therefore saves no work
at depth two. Removing both skips should restore the latest-only choice.

The [result](result.json) counts actual predecessor sets with row-clipped
bit masks. The small oracle independently tries all four-entry placements
on a 4 × 4 grid at every round, mixing depths and sites, including the
source. The fifth round alone has 1,581,580 placements per topology.
For both graphs the predicted minimum agrees for free source reads and
for a unit charge per read. This last test covers every intermediate
linear price between zero and one since the same plan attains both ends.

| Graph and placement | Intermediate site evaluations | Dense MAC slots | Source vectors read |
|---|---:|---:|---:|
| Residual, chosen depths | 12,328,944 | 1,817,976,766,464 | 4,202,472 |
| Residual, latest only | 12,590,065 | 1,856,480,624,640 | 4,462,572 |
| Skips removed, latest only | 12,068,844 | 1,779,623,460,864 | 3,942,370 |

The control without skips changes the function. It isolates the cause
of the placement choice. Dense MAC slots include padding and assume
direct lowering. The four intermediate planes require 4,194,304 sites
when computed once. The additional 8,134,640 sites with limited retention
are more consequential than the difference between the two placements.

## Why reducing width can reverse the decision

Give just the third layer an exact half-width format at the fourth
barrier. It can now save two sites in place of one but saves only
1023 more intermediate evaluations than the raw depth-two square.
It also forces 260,100 additional source reads. At a read price above
1023/260100 of an intermediate evaluation, even a free half-width
codec loses this comparison. The format is a conditional capability.
No lossy code was tested and the trace carries no activation values.

## Reproduction and limits

Run `python3 -B scripts/check_barrier_regeneration.py --output result.json`
at the linked commit with Python 3.12.16 and the archived trace.
[Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51683939990)
used the standard library only. Integer comparisons are exact. A site
evaluation is a complete convolution vector with common operations
omitted. These counts measure neither latency nor energy.

A compiler with separate group release, retained partial sums,
cross-site coding or external writes has a different feasible set.
The [earlier group stream](../2026-12-20-sdxl-groupnorm-stream/README.md)
illustrates this distinction. Reassess the bound if any such operation
is part of the target interface. A memory saving on this segment does
not describe a complete decoder schedule.
