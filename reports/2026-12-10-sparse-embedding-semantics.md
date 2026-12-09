# Same ordered products through sparse and dense instructions

On the tested RTX 4070 stack, sparse FP16 K16 agrees bit for bit with a compact
dense K8 instruction in all 1332 common-mask fixtures. It differs from dense
K16 on the explicitly zero-expanded matrices in 768 fixtures. The existing
eight-product arithmetic model explains every observed word. This is a scoped
instruction-compatibility result, not a new floating-point law, neural failure
rate or energy improvement.

## The comparison isolates execution from pruning

Start with FP16 A16×8 and B8×8 and one FP32 C16×8. Insert two selected positions
per four-wide chunk to obtain a 2:4 sparse A16×16, and scatter B's rows to the
matching positions. Other B entries take either zero or the finite value 32768.
All three paths preserve the same ordered nonzero products and the same C:

1. compact dense `mma.sync.m16n8k8`;
2. zero-expanded dense `mma.sync.m16n8k16`;
3. compressed `mma.sp.m16n8k16` with legal metadata.

No weight pruning, activation quantization or changed real-valued matrix product
is needed to produce the numerical difference. No neural model is executed.
Explicit PTX forms, compiler options, device/driver/NVRTC versions, all registers
and raw results are preserved. Three PTX operations do not establish three
native instructions or identify physical circuits; no SASS count is claimed.

The 111 base matrices comprise four nonuniform small-integer layout controls,
three existing carry fixtures, 56 cancellation fixtures and 48 finite-exponent
fixtures. Each is repeated under all six ordered 2-of-4 patterns and two values
for unselected B entries: 1332 correlated encodings, not independent networks.
There are no subnormal FP16 inputs, nonfinite operands or overflow cases.

All 18432 integer-control output words pass exactly before stress results are
interpreted. The initial expanded-A packing swapped two register slots and
failed this control; both original data and source are retained. The corrected
packing follows the official layout. No acceptance tolerance was changed.

## Results and independent checks

| Suite | Native input records | Direct sparse comparison | Independent model replay |
|---|---:|---|---:|
| Common row masks | 1332 | 0 compact/sparse differences; 768 expanded/sparse differing records | 511488 output words |
| Different masks per row and four-value chunk | 19 original matrices + 304 row oracles | 0 differences in 2432 original sparse words; 580 expanded/sparse differing words | 124032 output words |
| Seven prespecified accumulator/cancellation fixtures | 84 encodings | 0 compact/sparse differences; 48 expanded/sparse differing records | 32256 output words |

For row-dependent support, a single global compact B generally does not exist.
Each sparse row is instead compared to a separately gathered native dense K8
row oracle. Independent decoding verifies every gathered operand and C before
comparing bits. Replicated oracle rows are not additional independent matrices.

The producer-free checker reconstructs dense fragments, compressed values and
metadata. It checks the real product identity and replays all **667776 output
words** with exact rational arithmetic. It also rejects the original incorrect
fragment order and a malformed metadata control. The common-mask inputs remain
byte-identical after the general-mask refactor.

## A simple counterexample

Take all A values equal to one, C equal to 2^24, and the compact B column
`[1, 0, 0, 0, 1, 0, 0, 0]`. All output positions have the same scalar result.

| Real incoming C and compact products | Compact / sparse | Zero-expanded dense |
|---|---:|---:|
| C=2^24, products +1 and +1 in separate halves | 16777218 | 16777216 |
| C=−2^24, products −1 and −1 | −16777218 | −16777216 |
| C=2^24, products +1 and −1 | 16777216 | 16777215 |
| C=2^25, products +1 and +1 | 33554432 | 33554432 |
| C=0, products 1024, 2^−14, −1024 spanning the halves | 2^−14 | 0 |

These seven-fixture predictions were fixed before device execution; all 32256
witness words match them. The remaining two fixtures exercise full INT8-range
values with an exact first-rounding-boundary control. The last row supplies
an all-zero versus all-nonzero 128-value output block. A subsequent zero-block
gate would therefore make different decisions, even though no pruning error
was introduced. This is a constructed possibility, not its frequency in a model.

## Why the existing model predicts the difference

[MMA-Sim v3](https://arxiv.org/html/2511.10909v3), Algorithms 5/7 and Table II,
models Ada Lovelace FP16/FP32 using eight-product T-FDPA stages: raw product
exponents determine a 24-fractional-bit alignment, followed by FP32 toward-zero
rounding. The compact path has one such stage. A zero-expanded K16 path has
two; in these encodings each contains four selected products and four zeros.
An intermediate FP32 rounding can therefore discard a contribution retained
by the single compact stage. The tested sparse path follows the gathered
compact prediction. Its correspondence is finite conformance evidence, not
a proof of that hardware function on all inputs or on other GPUs.

The [PTX manual](https://docs.nvidia.com/cuda/archive/11.2.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma-sp)
defines the fragment/metadata interface. Sparse/dense performance counterparts
are already examined by [Sun et al.](https://arxiv.org/html/2206.02874v3),
Section VI. Neither a real matrix identity nor similar instruction performance
establishes numerical substitution equivalence. General arithmetic probing,
reduction-order effects and the dense model are established prior work.

## Reproducibility and research boundary

The [evidence capsule](statistics/2026-12-10-sparse-embedding/README.md) contains
every input/output, successful replay, both initial failure receipts and exact
executed/public source bindings. The initial pre-commit evidence harness refusal
is separate from the later expanded-register layout failure. Portable replay
uses the preserved rational checker and requires no GPU or neural checkpoint.

All jobs use the existing 3 GiB/2560 MiB/no-swap/two-CPU guard and the live
Windows free-space floor of 4 GiB. Maximum explicit native input/output allocation
is 4432896 bytes; CUDA context/compiler overhead is separate and recorded.
No model, package, checkpoint or neural capture was downloaded.

This gives a concrete test for arithmetic-preserving structural transformations
and a validated sparse-selection extension of an existing model on one device.
It does not establish a novel main PhD algorithm, a faster simulator, task
accuracy, or energy savings. Another model/seed sweep is not justified by these
counts. A broader method would need a distinct useful capability, a precise
equivalence domain and complete cost evidence against existing model/probing
tools. The finite inputs here already supply reproducible discriminating tests.
