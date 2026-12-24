# Can four E8M0 scales fit inside a 512-bit activation record?

The [earlier MX headroom check](../2026-12-21-mx-archive-headroom/README.md)
bounds possible maxima in each half of a 64-channel group using the
[GLUMBConv capture](../2026-12-09-glu-storage-residency/README.md).
Here the question is representation at the
[capacity boundary](../2026-12-25-barrier-regeneration/README.md).
This is a different network and a different computation. No SDXL
activation values are present.

## Contract

A record contains four groups of 32 E2M1 digits. Identify positive and
negative zero. Keep the 15 numerical values and four finite E8M0 scales
unchanged. Charge a concatenated stream with no padding, alignment,
index or decoder cost. The simple baseline is 544 bits. A second
control stores every record independently in 533 bits. The variable
code uses 512 bits when the scale exponent span is at most one,
539 otherwise. The root identifies a 27-bit extension, which is read
in sequence. Random access would have to locate the extensions.

The [codec](https://github.com/Vokerlee/tensor-inference-experiments/blob/88c088a9a3b52557eef80e0ccce995e9d3cb4543/scripts/e2m1_record.py)
checks the capacity inequalities and round trips all 3811 adjacent
headers. Sixteen groups of eight digits go through a radix tree
with four levels of low fields. Every arithmetic rank fits 32 bits.
Only counts for the mathematical converse use larger integers.

## Evidence and controls

For each of 56 packages the [checker](https://github.com/Vokerlee/tensor-inference-experiments/blob/88c088a9a3b52557eef80e0ccce995e9d3cb4543/scripts/check_e2m1_record.py)
verifies the manifest hash and reconstructs the archived INT8 values
using their dyadic steps. The new FP4 block exponent is the binary
floor exponent of the maximum magnitude minus two, clipped to
[−127,127]. Use exponent zero for an all-zero block. Choose the nearest
E2M1 magnitude, breaking ties by the even low bit. Every reconstructed
record is encoded and decoded in both storage formats. Exact equality
of scales and canonical digits is required.

For the original unavailable input, let q be the largest absolute
INT8 code in a half, in units of its parent step. Bound the maximum
between q minus one half and q plus one half, clipped to [0,127].
If a nonzero parent has an all-zero half, allow the full exponent
range for it. Propagate these intervals. A record always fits if
no two distinct blocks can differ by more than one exponent. It
always needs an extension if the largest lower endpoint exceeds
the smallest upper endpoint by more than one. Leave all other
records unresolved. The intervals bound the header decision only.

Each package contains 16 samples of 90 half-blocks. The channel stream
flattens the sample-major sequence including boundaries between samples.
The sample stream takes four successive stored samples of the same
half-block at a time. These samples need not be spatial neighbors.
The layouts contain exactly the same numerical blocks. Rearrangement
and possible waiting are unpriced.

## Result

| Layout | Records | Extensions on reconstruction | Guaranteed fit | Guaranteed extension | Unresolved |
|---|---:|---:|---:|---:|---:|
| Channel stream | 20,160 | 9,253 | 10,462 | 8,972 | 726 |
| Sample stream | 20,160 | 8,478 | 11,227 | 8,163 | 770 |

The lower extension count in channel order exceeds the upper count in
sample order by only 39 records. Thus even the ordering of total extension
counts is certified for the stated input intervals. The two streams need
10,571,751 and 10,550,826 bits on the reconstructions. The fixed control
uses 10,745,280 bits and separate scales use 10,967,040 bits. Every package
in both reconstructed layouts needs side data. The adjacent-scale method
cannot remove that store on this input. The smaller bit total alone cannot
justify an extra reorder network.

[Full results by package](result.json) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51686571514).
Use Python 3.12.16 at the linked revision and run
`python3 -B scripts/check_e2m1_record.py --output result.json`.
No model execution or accuracy inference is involved. Reopen the capacity
question for a code sharing information across records or a different
access contract. Preserving the sign of zero changes the count.
