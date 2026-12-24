# Sharing E2M1 scale space over a sequential region

[Independent records](../2026-12-25-e2m1-record/README.md)
needed extensions on both traversals of every reconstructed package.
Retain exactly those reconstructed values, four scales per 128 digits,
the two orders and the same zero convention. Replace independent access
with a sequential region of 360 records, each budgeted at 512 bits.

## A bounded code

The [verifier](https://github.com/Vokerlee/tensor-inference-experiments/blob/144117cf05de74d43719792e269d87d56f37431f/scripts/check_e2m1_stream.py)
uses three consecutive records per frame. Each record has 480 low bits
and one bare rank below 1,117,249. A mixed-radix encoding of three ranks
needs 61 bits. This leaves 35 bits per frame on average for 12 scales,
or 4200 bits in a region. The verifier serializes the 1501-bit body and
decodes it independently of the scale stream. No bits are borrowed from
another package.

For a pair of adjacent indices a and a+1, the distance of scale e is
zero inside the pair. Distances 0–5 emit that many ones, a zero and a
side bit. Six ones instead introduce the original eight-bit index.
The first frame sends a paid eight-bit anchor. For every following
frame the anchor comes from the previous 12 decoded scales. Use the
lower median of all endpoints e−1 and e, clipped to [0,253]. The first
anchor uses its own frame, requiring bounded staging. The width is
at most 14 bits per scale. All 254 × 255 anchor and scale cases are
checked.

The [same archived operands](../2026-12-09-glu-storage-residency/README.md)
give the [same scale intervals](../2026-12-25-e2m1-record/README.md).
For every possible next anchor store the least and greatest accumulated
length and the largest post-service backlog separately. Extend with
every feasible scale tuple in the Cartesian interval enclosure. It is
sufficient to keep these three extrema because each future cost depends
only on the anchor, and the queue update is monotone. Serving 35 bits
per frame gives backlog max(0, previous + emitted − 35), initially zero.

## Result on 56 packages

| Order | Always fit | Largest scale length on reconstructions | Upper bound including interval uncertainty | Greatest post-service backlog bound |
|---|---:|---:|---:|---:|
| Channel stream | 56 | 3445 | 3468 | 5 |
| Sample stream | 56 | 3459 | 3495 | 30 |

The bound includes the initial anchor. Both are below even 3960 bits.
Thus keeping the three roots separately at 21 bits each and using
33 bits per frame on average also suffices for **capacity**. The
backlog figures use 35 bits per frame only. A nonempty final queue
can need a drain, up to 6 bits on the reconstructed sample stream.
The producer backlog is neither a decoder schedule nor a measured
latency. The payload calculation assumes dense packing. No per-frame
alignment, restart index or simultaneous memory port is free.

A compiler choosing the best single paid center after inspecting
all scales also fits every reconstructed package in both orders.
Giving it an arbitrary seven-element scale palette without charging
the palette fits 51 of 56 under a one-tag-per-scale rule. The
causal method avoids inspecting later frames. It does not prove a
hardware advantage over software performing the same streaming code.

## Limits and replay

[Full bounds and controls](result.json) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51687103720).
Run `python3 -B scripts/check_e2m1_stream.py --output result.json`
at the linked commit with Python 3.12.16 and the parent archive.
Lengths, scales, digits and comparisons are integral. The original
unavailable activation values are covered only by the scale enclosure.
This is a storage test for a specified FP4 representation. It gives
no accuracy guarantee relative to BF16, no prevalence estimate for
unseen inputs and no binding to the SDXL activations. A different
stream can overflow. It needs a fallback or a check during production.
