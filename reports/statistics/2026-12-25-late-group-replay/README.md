# Can the last three output channels replace their inputs?

[Archived operator trace](../2026-12-01-decoder-source-consumers/README.md) ·
[Prior shortcut comparison](../2026-12-20-sdxl-shortcut-frontier/README.md) ·
[Earlier independent-field test](../2026-12-24-request-capacity/README.md) ·
[Certificate](result.json)

## Scope and prediction

The projected shortcut has a real reader. Its separate branch accuracy
is not part of this test. Move to the last three operations and require
the final BF16 RGB tensor before any display transform. The archived SDXL
nodes 161–163 give GroupNorm (32 groups, epsilon 0.000001), SiLU and a
128-to-3 convolution at 1024 by 1024. The coefficients and inputs below
are **constructed**. The hypothesis is that equal early moments and an
arbitrary three-word early code still cannot replace the original
information. The finite check requires exact neutral cancellation and
a final active gap greater than 1/4, with no error assigned to branches.
The gap is a check on the construction. It is not a quality threshold.

## How the remaining activations choose the answer

An early half of 524288 sites has four values (v, −v, w, −w) in
each group. All signs vary independently. The later half is constant
over sites. One group gets (0, 1, 1, 2), every other group gets
(1, −1, 1, −1). Each early group contributes the same first and second
moments. The full variance is one in either case. The mean is 1/2 for
the chosen group and zero elsewhere.

Each consecutive pair has normalization gains 1 and 3/2 and zero
bias. Apply exact normalization and round once to BF16, then apply
SiLU and round to BF16. At the center tap of the final convolution
the red channel weights the first pair by 3 and 2. Green weights the
second pair identically. Use a bias of −103/2 for both. Blue and
all other weights are zero. The test proves the intermediate rounding
bins with rational intervals and bounds the largest scaled partial sum
for any FP32 summation order. Round the output to BF16.

At an early position each neutral pair contributes 421/256 regardless
of sign. The selected pair contributes 25/128 or 257/512. The final
levels are −83/256 and −9/512, separated by 157/512. All 32 choices
are possible after the same early tensor. Returning the requested
tensor thus retrieves two bits of each early site in the selected
group. A single early state with no further source access must serve
every choice. It needs 64 bits per site even with arbitrary coding,
more than the 48 bits of three BF16 channels. If the choice is known
in advance, two bits per site suffice. If the activation is the identity,
each weighted pair instead cancels its early sign in exact arithmetic.

## Retaining less by reading complete vectors

The backing copy already exists. At the cut retain 1984 KiB out of
4096 KiB of signs. Group successive sites in stripes of 32. For each
pair of indices i and j store the two-bit XOR of group i at position j
and group j at position i. Rereading position i then recovers group i
at every position of the stripe. The check assigns 496 pairs to 31
single-read, single-write banks of 64 KiB each. Every site updates 31
two-bit entries. Forming a stripe needs 496 old entries, 992 writes
and a later read of 31 entries for decoding. This internal work and
routing are real costs. No timing is inferred from the bit count.

A separate small oracle enumerates all 65535 nonempty subsets of the
two-group, two-site, one-bit input space. Even allowing the probe
address to depend on the retained state and the requested group, at
most eight of 16 matrices fit one state. Two complementary cells work.

| Backing read per site | Whole-vector route | Spill 2112 KiB then read 66 KiB | Lower traffic |
|---|---:|---:|---|
| 128 B | 2048 KiB | 2178 KiB | Whole vector |
| 192 B | 3072 KiB | 2178 KiB | Spill |
| 256 B | 4096 KiB | 2178 KiB | Spill |

The script evaluates the two schedules at the specified memory. The
crossover is 1089 bits per access including overfetch. Width is the
cost of an exact backing access, not an instruction to quantize these
inputs. The already retained backing, original pass and final output
are common. The result changes if the link is idle, compressed backing
is available, metadata is free, addresses impose a different granule,
or the producer can release one channel group at a time. This is a
communication comparison. No trained activation distribution, speed,
task quality or energy is measured.

## Reproduction

[Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51679204050)
used Python 3.12.16 with the standard library only. Run
`python3 -B scripts/check_late_group_replay.py --output result.json`
from the repository root. Inspect the trace checksum in the output.
The archive is the only file input. Reopen for a trained suffix that
retains or loses separation after the actual final observation.
