# A fixed receiving-description collision in BF16/POT arithmetic

Two K128/N128 receiving matrices have the same complete pooled weight-prefix
and next-entry tables but amplify the **same complete source error** to
different values: 9/8 and 5/4. The two matrices also have identical nonzero
positions. The fixed difference survives explicitly declared FP32 products
and accumulation without rounding in this witness.

This establishes a limitation of that specified receiving description.
It is not a minimum-bit theorem, a source-observation impossibility result,
a neural benchmark or an established novelty claim. Additional prepared
information or access to weights changes the problem.

## Fixed receivers and source encodings

Only the first two entries of the first three receiving columns can be
nonzero. All remaining entries and output columns are known zeros; the
physical matrices are 128x128 throughout.

| Receiver | Column 0 | Column 1 | Column 2 |
| --- | --- | --- | --- |
| zero | (1,0) | (3/4,3/4) | (0,0) |
| quarter | (1,0) | (3/4,3/4) | (1,1/4) |
| half | (1,0) | (3/4,3/4) | (1,1/2) |

The quarter/half pair has exactly the same nonzero-entry positions and
nonzero-column count. Its distinction therefore cannot be explained by a
different simple sparsity mask or a change in matrix dimensions.

BF16 source values are partitioned into four groups of 32. In the first
group the source starts with `(1,1/2,8)` for the INT4 candidate or
`(1,1/2,128)` for INT8; every other entry is zero. Symmetric current-range
POT encoding, with limits 7/127 and nearest-even integer rounding, selects
step 2 in the first group. Its codes start `(0,0,4)` or `(0,0,64)`.
Other groups have the declared zero-group exponent 0.

In both candidates the residual is exactly `e=(1,1/2,0,...,0)`.
The anchor coordinate's receiving weights are zero. Within each encoding,
the complete original source, reconstructed source, integer codes and scale
metadata are identical across receivers. The residual is identical even
across the two encodings. Its maximum is A=1 and absolute sum S=3/2.
These are proposed INT encodings, not measured FP8 or hardware INT modes.

## What the receiving descriptor retains

For each column sort absolute receiving weights in decreasing order. Let
`P_j(k)` be its first-k sum. The declared runtime receiving information is
dimensions/types and the pooled tables
`F(k)=max_j P_j(k)` and `V(k)=max_j next_weight_j(k)`.

All three receivers have exactly the same values at **every** integer rank:

- F(0)=0, F(1)=1 and F(k)=3/2 for k=2,...,128.
- V(0)=1, V(1)=3/4 and V(k)=0 for k=2,...,128.

The dyadic native FP32 metadata used by the earlier prefix decoder is
identical too. Neither increasing the integer-rank sampling density nor
providing more source statistics distinguishes the quarter/half pair
through this receiving interface; the full source is already shared.

Sparse weight coordinates, canonical full-matrix hashes and per-column
norms are retained separately as verification information. They are **not**
included in the specified runtime descriptor. A free matrix identifier,
matrix-specific program/table or additional weight statistics could also
distinguish the receivers; their information and access cost belong to a
different interface.

## Complete numerical results

The three receivers and two encodings give six fixed cases. Every case
computes original-source, quantized-source and residual receiving products
separately. Each scalar multiplication rounds to nearest-even FP32, followed
by 128 ordered nearest-even FP32 additions from positive zero. The output
difference is rounded FP32 subtraction. This is a declared software
reference, not arbitrary accelerator, GPU or custom arithmetic.

| Receiver | Maximum original-minus-quantized output | Sharp real A/S envelope | Current prefix bound | Full T2 bound |
| --- | ---: | ---: | ---: | ---: |
| zero | 9/8 | 9/8 | 11/8 | 9/8 |
| quarter | 9/8 | 9/8 | 11/8 | 9/8 |
| half | 5/4 | 5/4 | 11/8 | 5/4 |

The entries hold for both encodings. All nonzero operands are BF16 values;
all products and partial sums happen to be exactly representable in FP32
here. The independent audit checks that exactness operation by operation.
The residual receiving outputs equal the separately computed original-minus-
quantized outputs in this witness; this does not assert such an identity
for arbitrary rounded contractions.

A decoder required to be sound uniformly over receivers compatible with
only this F/V information must permit at least 5/4 on the 9/8 receiver as
well. The indistinguishable pair therefore forces a relative gap of at least
10/9 for this descriptor, even with full source access. It does not show
that the current decoder's 11/8 bound is optimal. Per-column norms can
distinguish the matrices.

The full T2 norm bound is also below the current prefix bound in this fixed
case. Thus the opposite ordering found throughout the earlier
[SANA comparison](2026-12-12-norm-bank-fairness.md) is not a universal
dominance theorem. Both the positive data result and this limitation remain
useful when choosing what information an observer must retain.

## Reproducibility and trace coverage

[Hosted run 49015899618](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49015899618)
used source `db45e15a3608c3f565959a26c70fd19e1a220ef6`, immutable tag
`research/prepared-profile-collision-source-20261212`. Nine tests passed,
including rejection of changed descriptors, quantizer codes/scales,
receiving outputs, native operations and trace references.

The independent oracle imports no producer/quantizer/envelope algorithms.
It reconstructs the fixed sources and receivers with rational arithmetic,
independently encodes RN32 operations and searches ordered FP32 words for
upward metadata/root bounds. All 129 F/V ranks, all six cases and 2,304
receiving output words are replayed. Five unique product/partial-sum traces
represent 589,824 logical scalar operations through explicit per-output
references; all 1,280 operations in those unique traces are checked.
Trace interning removes duplicate storage while retaining every role/lane.

[The manifest](statistics/2026-12-12-prepared-profile-collision/manifest.json)
records source/log/capsule hashes. [The complete capsule](statistics/2026-12-12-prepared-profile-collision/evidence.zip)
contains the source words/codes/scales, all descriptors, sparse matrix
coordinates with explicit zero completion and full-word hashes, every
output and trace reference, all unique traces, and the independent audit.
It is 3,941 bytes. The formal private theorem note is not published here.

Producer: 0.68 s CPU, 0.71 s wall, 45,608 KiB peak RSS. Audit: 0.72 s CPU,
0.73 s wall, 23,404 KiB peak RSS. These are hosted verification costs only.
The unchanged 512 MiB/180 s CPU/200 s stage wall/eight-minute job/8 MiB
capsule caps held. No numerical code ran locally; no external model,
weights, new network inputs, paid runners, caches or artifacts were used.
