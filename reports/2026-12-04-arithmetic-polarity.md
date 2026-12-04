# Arithmetic polarity: a weak whole-vector activity result

Whole-vector sign/complement coding is screened as a possible lossless companion
to activation quantization. It does not change precision or save matrix products.
The data come from one existing image's native DINOv3 V at 256/512px, concatenated
across heads and quantized per row into K256 chunks. Each stream begins at zero;
physical tail padding and flag transitions are included.

This is generic data characterization. Head-concatenated V is not asserted to
be an existing downstream linear operator's input, nor are these sequences
observed array issue traces. There is no new model execution or quality test.

## Arithmetic scope

For a complete integer row `a` and unchanged receiving weights `W`, sign coding
uses `t=-a`, so `aW=-tW`. Byte complement coding uses `t=-a-1`, so
`aW=-tW-sum_rows(W)`. Prepared weight sums and output scalar/vector corrections
avoid a second dense matrix product, but their delivery and arithmetic cost
remain real. The current FP32 output port does not become an encoded integer
port automatically. Exact integer identities are distinct from an arbitrary
floating-point accumulation or signed-zero contract.

One flag per entire reduction permits that output-only recovery. Independent
per-byte bus-invert flags cannot use the same one-sign correction. Ordinary
BIC instead requires lane decoding. The comparator has one flag per byte,
whereas the whole-vector controls have one flag per K256 vector.

## Complete counted activity

The table combines payload and flag transitions, assigning equal unit weight
to each toggled wire. This is neither a capacitance-weighted power estimate
nor a full datapath energy model.

| Resolution | Raw toggles | Whole-vector negate | Whole-vector complement | Per-byte BIC |
|---|---:|---:|---:|---:|
| 256px | 4,472,950 | 4,449,919 | 4,458,922 | 3,465,118 |
| 512px | 17,010,084 | 16,962,739 | 16,984,156 | 13,296,462 |

Relative reductions are 0.515%/0.278% for negation, 0.314%/0.152% for
complement, and 22.532%/21.832% for per-byte BIC. The latter is a known coding
baseline with additional flags and decoders, not an arithmetic-decoder-free win.

Negation preserves zero operands. Complement changes 4,567/110,124 originally
zero codes to nonzero in these two cases; it also creates some zeros. Both
directions are retained. Padding, zero gating, encoder feedback, result signs,
weight-sum delivery and actual lane/register behavior can change the outcome.

## Decision and comparison boundary

The inexpensive whole-vector candidates show less than 0.6% counted activity
reduction before charging control/output costs. This is a weak main optimization
on this data; a useful future variant needs a different demonstrated mechanism.
The result does not reject all encodings or other activation distributions.

[Operand HD optimization](https://arxiv.org/abs/2002.05293v1) already combines
weight ordering/clustering and hardware address support. [Computational invert
coding](https://bfeinberg.com/papers/isca-2018/paper.pdf) already absorbs binary
complementing into arithmetic correction for crossbars. Their specific mappings
and objectives differ, but neither generic switching minimization nor arithmetic
recovery alone establishes novelty.

All 48 streams, flags, hashes and reproduction instructions remain in the
[verified evidence capsule](statistics/2026-12-04-arithmetic-polarity/README.md).
