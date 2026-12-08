# Scale placement changes Winograd state and vector work

A checked F2 collector now performs the vertical output inverse in INT32,
then scales its results and accumulates the horizontal inverse/K sum in FP32.
It retains six planes rather than the earlier full-integer collector's ten,
and scales half as many values as the early-scaled FP32 control. A packet-backed
version actually reads, decodes, updates and rewrites its two integer planes.
All 4,521,984 output words match the dense mixed collector exactly.

This establishes arithmetic/storage controls, not a new convolution algorithm,
quantizer or measured hardware improvement. The stronger early-scaled control
already uses six planes. Adaptive integer width saves only 5.73% of vertical-
state payload beyond a zero-gated INT24 control with INT32 fallback. Allocation,
bank layout, metadata service and the rest of the operator remain essential.

## Matched arithmetic boundaries

All variants use the same 48 frozen SANA decoder operators from two existing
inputs, their complete captured windows/output channels, producer code grids,
compatible prepared weights and required signed-INT8 digit products. No extra
receiving multiplication selects a policy. The complete integer variant replays
every historical source/weight/group/output identity. The other collectors
consume the same already computed coordinate vectors.

Let g identify a K group, m a spatial tile and n an output channel. P[g,m,n,i,j]
is the integer dot at transformed coordinates i,j in 0..3. The source scale is
2^e[g,m]; the FP32 weight step s[g,n] is shared across all 16 coordinates of the
prepared group. The F2 inverse matrix is
`A = [[1,1,1,0], [0,1,-1,-1]]`.

The full-integer control forms `A P A^T` before conversion and scaling, then
adds scaled groups in FP32. The mixed control forms the vertical `A P` in
INT32, scales its eight entries and accumulates the horizontal inverse directly
into four FP32 output planes. The early control scales all sixteen entries
before both inverse axes. These are real-linear rearrangements with different
FP32 rounding contracts; equality over real arithmetic does not imply matching
bits. The source-only INT32 certificate and checked prefixes prevent overflow.

For G groups, M windows and N output channels in one panel:

| Collector | Retained planes | Retirement conversions/scales | Integer additions | FP32 inverse/K additions |
|---|---|---:|---:|---:|
| Full integer inverse | 6 INT32 + 4 FP32 | 4GMN | 24GMN | 4(G−1)MN |
| Mixed vertical inverse | 2 INT32 + 4 FP32 | 8GMN | 16GMN | (12G−4)MN |
| Early scaled inverse | 6 FP32 | 16GMN | 0 | (28G−4)MN |

The total number of inverse/K additions is unchanged; their type and placement
change. Every converted value also pays the declared power-of-two source scaling
and general weight scaling. Scale metadata, incoming product-provider scratch,
digit reconstruction, frontend state and a retired vector are additional costs.
The fixed array interface returns FP32 digit products: converting their exact
integer-valued results back to INT32 is a separate receiving operation. It is
not included in the post-inverse retirement conversion counts in the table.
The offline product provider materializes an M-row coordinate plane; it is not
a proven vector-only hardware producer.

## Measured arithmetic differences

| Collector | Pooled relative L2 against original FP64 convolution | Additional arithmetic L2 / original reference norm | BF16 words changed from integer control |
|---|---:|---:|---:|
| Full integer | 0.020697986960 | 0 | 0 |
| Mixed vertical | 0.020697986880 | 5.2207e−8 | 220 |
| Early scaled | 0.020697987113 | 6.3390e−8 | 317 |

The mixed variant changes 2,216,380 FP32 words, despite a small aggregate
arithmetic discrepancy. This is a useful distinction between bitwise equality
and numerical closeness. Its 220 changed BF16 stores are not zero, and pooled
error does not guarantee every output or a complete network's behavior.

All three campaigns preserve the same control results: initial dense collector,
actual packed state, and a stronger final implementation that removes a dead
write. The final value of the second vertical prefix feeds retirement immediately
and is overwritten in the next column/group; neither storage path needs to write
it back. This reduces both from six to five state writes per column/window.
Each performs five corresponding reads. Do not attribute this dead-store
elimination to compression.

The aggregate retirement conversion/scaling counts are 8,847,360 / 17,694,720 / 35,389,440
for integer/mixed/early. These describe the common prepared operator. They do
not include input alignment, transforms or possibly wider digit work relative
to a separately prepared raw post-INT8 baseline. The latter remains a stronger
complete quality/cost comparator; this study does not establish domination.

## Actual packed state and stronger controls

Each integer-vector packet has two header bytes: mode and valid length. Modes
are zero, signed16, signed24 and signed32. Payloads really use those widths;
signed24 decoding reconstructs sign bits explicitly. INT32 fallback is tested
on boundary/adversarial inputs. No frozen-state write needs it, but that is
an observation, not a universal bound permitting its removal.

The collector retains encoded vectors rather than duplicate dense integer
planes. Reads return a single owned INT32 scratch vector, and writes re-encode
the current result. A logical 32-bit offset per retained vector is charged.
Python objects do not implement a bounded physical arena: fragmentation,
metadata/index ports and allocation policy remain unverified.

Final totals over 138 independent panel scopes are 345,600 reads and 345,600
writes. The following comparisons count valid payload bytes, before metadata:

| Storage control | Vertical-state read/write payload bytes |
|---|---:|
| Fixed INT32 | 353,894,400 |
| Zero-gated INT32 | 313,917,440 |
| Zero-gated INT24 with INT32 fallback | 235,438,080 |
| Adaptive zero/INT16/INT24/INT32 | 221,945,088 |

Actual packet headers add 1,382,400 bytes. Index traffic is not included in this
payload table. The fixed24/fallback control is an accounting comparator, not
another executed storage backend. Adaptive payload is 29.30% below zero-gated32
but only 5.73% below the stronger zero-gated24/fallback control. Noisy comparisons
against unconditional INT32 would overstate the incremental benefit.

Per-panel logical peaks, including packed payload, offsets and four FP32 planes,
are 89.06–92.06% of the corresponding dense six-plane state. These are individual
panel inventories, not a simultaneous network peak or guaranteed SRAM reservation.
The two integer planes form only part of result state. A fixed24 fast arena plus
a wide spill path would require an explicit full spill budget and traffic model.

## Bank-address witness and fixed interface

An independent address model studies generic 32/64/128 banks with 32-bit words.
Packed INT24 needs 96 words for 128 values; INT32 needs 128. Across-lane packing
is essential: storing each INT24 scalar in its own 32-bit lane word still
reserves 512 bytes and accesses 128 words.

For 128 banks, contiguous INT24 slots start at bank offsets 0,96,64,32 in a
four-slot cycle. With an independent row address per bank, every slot needs
at most one word from each active bank. A single shared row address instead
requires 1,2,2,1 issue groups. Fixed aligned INT32 needs one group in that same
shared-row scenario. A 512-byte vector-reassembly buffer is explicitly charged
by the address witness; rotation, codec and metadata service remain additional.

Individually aligning every nonzero packet to a 512-byte transaction can erase
the INT16/INT24 transfer saving. A separate mode table can avoid inline-header
boundary crossings, but needs actual storage and accesses. The array still
returns 128 FP32 scalars; encoding after this interface does not widen it or
accelerate its cadence. Fewer active SRAM words and fewer vector transactions
are distinct claims. No target bank mapping, chip cycles or joules are inferred.

## Prior work and reproduction

Scale placement, integer Winograd and partial-sum compression are established.
[Pan et al.](https://arxiv.org/abs/2412.19867v2) already combine live group scales
and quantized output transforms; their learned transform preparation is a
separate mechanism. [NVDLA precision documentation](https://nvdla.org/hw/v1/ias/precision.html)
also makes internal truncation/conversion boundaries explicit. This study
tests a specified shared-code arithmetic/storage boundary; it does not claim
novelty for moving a scale or detecting integer width.

[All statistics and resource observations](statistics/2026-12-08-mixed-inverse-state/README.md)
retain three operator campaigns, all per-region error data, code/weight/output
fingerprints, state widths, stronger-control accounting and 144 address cases.
The immutable `snapshot/mixed-inverse-source-2026-12-08` tag retains executed
source history. Using the old hash-bound operands and local weights:

```sh
python scripts/probe_mixed_inverse_stream.py --parent results/compatible-integer-modes-packed-20261206/report.json --output results/mixed-inverse-replay --packed-state
python scripts/banked_integer_vector.py --output results/mixed-bank-replay/report.json
```

The old parent/operand chain is described in the
[typed integer stream study](2026-12-07-compatible-integer-stream.md).
The final regression suite passes 512 tests, including independent integer
matrix/FP32 graph checks, packet byte-boundary tests, malformed data rejection,
wide fallback, bank reconstruction and corrupted-count detection. CPU replay
times are not accelerator timings. No models or activation captures are added.
