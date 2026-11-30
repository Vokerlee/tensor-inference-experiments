# Reusable source quantization through a complete decoder

Exploratory, 2026-11-30. [Raw evidence](statistics/2026-11-30-producer-grid-decoder/README.md),
[case metrics](2026-11-30-producer-grid-decoder/cases.csv),
[matched controls](2026-11-30-producer-grid-decoder/controls.csv) and
[complete layer statistics](2026-11-30-producer-grid-decoder/calls.json) are preserved.

Each changed convolution quantizes its source once on disjoint spatial/channel
cells, before overlapping windows are gathered. Channel groups have 32 values;
source and final physical K256 operands are INT8. Window scales are reconciled
into bounded integer working values before shift/add transforms. All 24 dense
3x3 convolutions with at least 128 output channels are changed. The floating
control transforms the same quantized source, retaining identical prepared
integer weights, final operand interface and inverse transforms.

The current adapter creates codes inside each convolution call. It does not
globally replace a producer tensor shared with other graph consumers. A future
compressed-storage schedule must account for those consumers, vector operations
and any retained floating copy before attributing avoided writes to these counts.

## Numerical results on one reused input

| Transform / spatial grid | Working format | Image PSNR versus original, dB |
|---|---|---:|
| F2 / grid2 | Integer16 | 49.274567 |
| F2 / grid2 | Floating control | 49.274725 |
| F4 / grid4 | Integer16 | 41.865047 |
| F4 / grid4 | Integer24 | 41.905906 |
| F4 / grid4 | Floating control | 41.905906 |

F4 Integer24 is bit-identical to the same-source floating control in both raw
and clipped final outputs. This is an observed equality on one input, not a
universal proof. F4 Integer16 differs from its control (raw relative MSE
3.47e-4) despite similar aggregate PSNR against the original. F2 Integer16
has a much smaller control discrepancy (raw relative MSE 6.37e-7).

In F2 Integer16, alignment changes 590 of 7,465,992,192 examined source-value
occurrences. F4 Integer16 changes 5,358,668 of 4,199,620,608 occurrences;
Integer24 changes none. Occurrences include repeated windows, not unique
source elements. Larger integer working width can therefore matter even when
final operands have the same INT8 format. It adds preprocessing cost.

## Traffic boundary

Across changed convolution invocations, the source representation contains
1,866,498,048 logical INT8 payload bytes, compared with 3,732,996,096 BF16
bytes for those same source elements. These are sums across layers, not a
simultaneously resident tensor. F2 scale metadata adds 29,164,032 bytes;
F4 adds 7,291,008. Raw observer buffering, layouts and producer/consumer
scheduling remain unimplemented in hardware.

At a hypothetical 256-byte transfer width, F2 grid2 cells with inline 2-byte
scale records consume the same total transactions as BF16 when every cell is
separately aligned. Concatenated packing approaches half the traffic but needs
legal staging/addressing. F4 grid4 has larger cell packets and a different
padding cost. Source-storage and transformed-operand edges are alternatives
in a fused design, so their ledger totals must not be summed as actual traffic.

These results support further numerical/scheduling tests of this composition.
They establish neither novel quantization, accepted generation quality,
complete-system energy savings nor target hardware throughput.
