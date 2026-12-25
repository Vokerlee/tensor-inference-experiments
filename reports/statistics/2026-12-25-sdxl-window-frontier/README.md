# How many activations must survive an unfinished window?

A one-visit program with 128 KiB cannot implement the stated W8A4
convolution, even if it keeps only information needed by the rounded
output. Two software stripes fit the same **working** store if a producer
can supply 1,510 extra vectors. Both answers concern an exact boundary
before residual addition. This is neither native SDXL quantization nor a
measurement of image quality or hardware speed.

## What was predicted

The [frozen test](https://github.com/Vokerlee/tensor-inference-experiments/blob/752505c659ba5e4b911c10d5273b6d197cd83511/data/sdxl-window-frontier-20261225/README.md)
predates the coefficient check. It uses the geometry from the
[decoder trace](../2026-12-01-decoder-source-consumers/README.md)
and the checkpoint transport from the
[trained RGB test](../2026-12-25-trained-rgb/README.md).
It does not reuse the output filter or assume a freely supplied query
as in the [designed selector](../2026-12-25-late-group-replay/README.md).
The [overlap test](../2026-12-18-overlap-rounding-support/README.md)
motivates checking the actual scale available to each consumer.

The probe uses one predetermined internal tensor pair, not a held-out
model. Shape, revision and motivation were known. The numerical prediction
concerns different weights. The second checker shares the input and is
an arithmetic audit, not a second prediction.

## Inputs and answers

Events 156 and 158 share storage between SiLU and the last square
3 by 3 convolution of the last decoder residual block. The trace
gives 128 channels, side 1024, stride one and zero padding of one.
Only the FP32 weight and bias ranges of
`decoder.up_blocks.3.resnets.2.conv2` were used, 590,336 parameter
bytes, plus index data. [Digests and operator options](certificate.json)
identify the SDXL base 1.0 VAE revision, trace and W8 payload. No
trained inference was run.

Use finite BF16 inputs at SiLU, round SiLU to BF16, choose the
smallest covering dyadic step per full window and round to signed
digits from −7 through 7. The [exact contract](../../../data/sdxl-window-frontier-20261225/README.md)
fixes per-output W8 scales, integer accumulation, bias and both final
roundings. All comparisons are exact. No output tolerance was fitted.

| Frozen condition | Primary result | Separate check |
|---|---|---|
| All corner matrices injective | Four ranks 128 modulo 65537 | Nonzero integer determinants, 815, 813, 811, 814 bits in tap order |
| Four possible steps from actual future inputs | 25 early lane profiles, 8 probe digits per step | Rational bounds on SiLU and BF16 rounding certify all digits |
| Every output can reveal a raw change | 4,608 of 4,608 cases pass, least margin 1,692 integer units | All pass using a different reachable run and spacing bound |
| At least 2N − 13 independent sites | 2,035 sites imply 1,209,632 bits or 151,204 bytes | [Cut audit](geometry.json) also tests the subsequent 2N − 8 proof |

The first margin uses the length **between endpoints**, not the
number of integers in a run. At the tightest tested combination,
output 13, tap 2, exponent −5, a reachable interval from −2,142
through −95 has span 2,047. An equal-output run spans at most
355. The [second check](arithmetic.json) obtains a minimum margin
of 2,028 using its own intervals. These margins are not model errors.

## Why this tests a memory requirement

Run a deterministic program with each of the 128 lanes chosen from
the 25 certified early inputs. At the first cut with three complete
rows or three complete columns, choose a common direction towards
unfinished output centers. Each selected site is a corner of its own
window. After transposition there are three complete rows and at
most three complete columns.

- If a row has at most one seen site, two complete rows lie on
  one side of it. In all but one column at least two earlier sites
  face a hole within two steps in that vertical direction. The
  horizontal shift can lose one more column.
- Otherwise each mixed row supplies two directed incidences summed
  over both signs. Count horizontal holes first. Then mark horizontal
  triples that are fully seen, including known padding. Count vertical
  holes in this mask, only from marked triples. The two counts are
  disjoint. Averaging over signs gives at least N − 4 from each.

This yields 2N − 8 sites, a **post-prediction improvement** to 2,040
sites and 151,576 bytes. The line automaton checks both one-dimensional
claims. Exact order minimization on sides 3 and 4 and enumeration of
the eligible masks on sides 5 and 6 challenge the argument. Finite
enumeration alone does not establish a bound for side 1024.

Within the selected sites take the last differing corner in the
chosen direction. Its other neighbors are fixed or further along.
At some step the digit vector differs. Full rank forces a changed
integer sum at some output. A single unseen site can set that step
with its first lane and sweep a consecutive interval with its other
lanes. A monotone rounding map hiding the change throughout that
interval would be constant throughout it, violating the span test.
This same variation prevents premature emission.

For one visit per site, equal states must leave the same set of
sites to visit. Otherwise a common stream of constant future replies
would force a repeat or an omission. Fixing nonselected earlier
values therefore permits only one assignment on the selected sites
for each state. With independent uniform early inputs each state has
probability at most 25 raised to −128 times the selected count. This
prices even encoded partial sums and data-dependent orders.

## A program that pays for the missing information

[The stream](../../../scripts/window_stripe.py) returns one scale and
nine signed vectors per output, in filter order. A site's smallest
covering exponent fits one byte. When the patch exponent increases,
a nonzero nearest digit n can hit a coarse midpoint only at the
shift one past its trailing zero count. Store four bits and the
correct decision at this possible tie per lane. This costs 81 bytes
per site. Delay decoding until the largest exponent of the nine
sites is known. A raster with source pitch P needs 2P + 3 records.
The reference produces the input of the same integer dot. No
alternative learned weights, rounding path or reduced outputs are
used.

[Schedule audit](stripe.json) checks 1,616,812 rounding comparisons
over 65,280 finite BF16 words. Four shifts suffice to reach zero.
Eight small geometry checks cover padding, the last row, extreme
exponents, ties, different splits and seam lifetimes. They require
the same exponent and every tap lane as direct rounding, emit every
center once and count visits per address. The large-image charges
below are derived from the schedule, not measurements of interpreter
memory. These are development controls, not additional blind tests.

| Program | Record store, bytes | Extra site visits |
|---|---:|---:|
| One raw raster | 525,056 | 0 |
| One packed raster | 166,131 | 0 |
| Five balanced raw stripes, pitch at most 207 | 106,752 | 8,192 |
| Two packed stripes, pitch 513 | 83,349 | 2,048 |
| Same, reversing rows and retaining 269 seam rows | 126,927 | 1,510 |

The allowance of 4,096 additional bytes covers serialized staging.
For example, reserve 256 for the current BF16 vector, 128 for the
packed write, nine 128-byte read slots, 256 for one expanded tap,
512 for one accumulator vector, 256 for BF16 output and 1,536 for
scalar arithmetic and control. The sum is 4,096. There is no overlap
assumption or row-alignment guarantee. Immutable weights and the
producer are separate. A five-stripe raw traversal can also keep
39 rows at each seam with alternating directions and reuse the same
slots, reducing extra visits to 7,880. Neither raw example is an
optimality claim.

With fixed reads, a cut exposing m sites and with R earlier sites
read again needs at least (m − R) × 128 × log2(25) bits. Give those
R values to the decoder and apply the same distinction to the rest.
The budget holds information for at most 1,764 sites. Hence any
fixed order needs at least 276 repeats. For the indicated left
stripe first, just before its last row, the bottom two seen rows
and the right two columns of the prefix expose 3,068 sites toward
the lower right. This forces 1,304 repeats for that order. The
schedule uses 1,510, or 386,560 extra BF16 input bytes. This lower
bound does not price arbitrary reads selected by future data.

Each packed visit costs an exponent reduction and 128 encodings.
Each delivered row inspects nine headers and decodes up to nine
vectors. This work, local traffic and the cost of making a source
replayable preclude inferring a speedup from footprint. A live full
BF16 producer costs 256 MiB. If it is unavailable, regeneration or
spilling needs its own accounting. Larger working memory admits a
single pass in software. A compiler that can change the point at
which the output is required, or the allowed errors, changes the test.

## Replay

From the repository root with CPython 3.12.16 and the standard library,
use the [bounded workflow](../../../.github/workflows/window-frontier.yml)
or the following commands. The first two commands use HTTP ranges
from the pinned checkpoint by default.

```sh
python3 -B scripts/check_window_frontier.py --output certificate.json
python3 -B scripts/audit_window_frontier.py --certificate certificate.json --output arithmetic.json
python3 -B scripts/audit_window_cuts.py --output geometry.json
python3 -B scripts/check_window_stripe.py --output stripe.json
for file in certificate arithmetic geometry stripe; do
    cmp "$file.json" "reports/statistics/2026-12-25-sdxl-window-frontier/$file.json"
done
```

[Primary](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51843315966),
[cross-check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51843802913)
and [software control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51844830885)
identify the hosted executions. The final execution reproduces
the previous three JSON records byte for byte.

## One-shot producer and auxiliary memory

This follow-up is a deduction after the prediction. Keep the same
weights, input alphabet and output contract. Now the producer issues
each site only once. The receiver accepts tagged coordinates in either
output order. Compare auxiliary transfers at two different source orders,
charging all input-dependent state. The [layout check](storage.json)
uses the pinned arithmetic premise above. It performs no inference.

**Raster lower bound.** The fast store holds at most 1,048,576 bits.
Only a write changes the auxiliary store. Allow 2,048 data bits plus
64 bits of addressing and control per write, no timing channel.
Reads cannot modify the store. Initially fix the history before a
band of two rows, leaving at least one later row. Vary all but the
rightmost site of each band row. Each is a lower-right exposure in
the earlier argument. The number of distinct joint states required is
at least `25^(128 × 2046)`. With at most w writes there are at most
`2^1048576 × (1 + 2^2112 + ... + 2^(2112w))` states. Comparing exact
integers forces at least 80 writes on some continuation. The hard band
can be selected after any history of early words. Concatenating 511
such bands gives at least 40,880 writes on one input, even before reads.

**A program under the same resource limits.** Use 512 local lines
of 256 bytes. Reserve 16 lines for staging. Three 81-byte records fit
per data line. A full raster ring fits in 684 lines by extending its
period to 2,052 records. Thus 188 auxiliary lines (48,128 bytes) suffice
for a raster implementation. This is a feasibility control, not a
claim that the raster write bound is attained.

For the other order deliver columns 0 through 512 top to bottom,
then 513 through 1023 bottom to top. The second stripe also needs
columns 511 and 512. The 1,029-record ring uses 343 lines, leaving
153 local lines for 229 seam pairs. Push the first 795 pairs to
the auxiliary stack, right record before left. Transfer three records
per line. Popping in reverse order restores left before right.
One line for packing and a pair fit the serial workspace. The
[reference](../../../scripts/check_window_storage.py) checks all
stack addresses, 530 writes, 530 reads and zero repeated source
visits. Five small direct comparisons check the actual stream,
including tap order, end drains and odd packing boundaries.

The split requires at least 96,886 bytes of auxiliary state by the
3,068-site cut. The stack uses 135,680. With this amount available to
**both** programs the difference is at least 39,820 transactions
in the worst-case comparison, counting only auxiliary traffic. With
48,128 bytes the raster fits and that split is excluded. These differ
from the byte-packed replay case above because both the access contract
and line layout have changed.

A result store used for revisable partial sums is an auxiliary store
under the same charging rule. An already live, readable source, a
reordering buffer, reorder-sensitive outputs, larger messages or hidden
metadata change the problem. Include any extra asymmetry in the producer
and consumer costs before using this difference. The bound grants no
latency or energy ratio. At 256 bytes per site the common input alone
is 256 MiB.

[Hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51846504356)
uses the existing certificate as a premise, with a separate standard
library job for the new storage argument.

```sh
python3 -B scripts/check_window_storage.py --output storage.json
cmp storage.json reports/statistics/2026-12-25-sdxl-window-frontier/storage.json
```
