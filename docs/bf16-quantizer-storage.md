# BF16 source storage and later integer quantizers

This reference tests a storage contract, rather than a new floating-point
arithmetic principle. Shared-bias minifloats, base-relative coding and lossless
exponent compression are established; see
[Block Minifloat](https://openreview.net/pdf?id=6zaTwpNSsQ2),
[BDI](https://users.ece.cmu.edu/~omutlu/pub/bdi-compression_pact12.pdf) and
[SplitZip](https://arxiv.org/html/2605.01708v4).
Numerical identity alone does not establish a hardware benefit.

## Why the existing continuation contract matters

The existing eight-bit integer plus continuation-bit source reference preserves
specified coarser power-of-two rounding decisions. It cannot answer arbitrary
nonbinary-grid queries. For example, BF16 values 0.5625 and 0.56640625 both have
integer code 1 and a false continuation bit in a cell with maximum 127. On a grid
with step 1.125, their nearest-even integer codes are respectively 0 and 1.
This is a contract limitation, rather than a bug in the existing binary codec.

## Max-relative reference format

`scripts/bf16_quantizer_storage.py` accepts finite BF16 values widened exactly
to FP32, in rows aligned to 32 values. Each cell stores its exact positive BF16
maximum word `H`. Positive BF16 bit patterns have the same ordering as their
values. Let `b=max(H-1023,0)` and `r` be a value's positive magnitude word.
The dense magnitude rank is `max(r-b,0)`, in ten bits, plus one sign bit.
Its 32 eleven-bit words occupy exactly 44 bytes, and the maximum adds two bytes.

The highest 1023 positive BF16 patterns below the maximum reconstruct exactly.
Smaller magnitudes reconstruct zero in quantizer-only mode. Their maximum
possible magnitude `D` satisfies `D/A <= 129/32768`, where `A` is the cell's
numeric maximum. The zero cell is handled separately. Exact rational checks
cover all 32,639 positive finite BF16 maximum patterns, including subnormals.

For a containing symmetric integer quantizer with magnitude limit `L<=127`
and scale `s>=A/L`, every discarded magnitude therefore satisfies
`D/s <= 16383/32768 < 1/2`. The margin also survives ordinary correctly rounded
FP32 division. Such values still round to integer zero. All retained source
values are exact, so nearest-even integer codes remain unchanged. The producer
and receiver must agree on this arithmetic and containment contract.

Receiver groups must contain complete source cells, ensuring their maximum is
at least each participating cell maximum. The exact headers can select POT,
dyadic3 or general containing scales. The original maximum is needed here;
headers that preserve only POT range classes are insufficient for this purpose.

The packed quantizer-only representation uses 46 bytes per 32 values, versus 64
for BF16: 28.125% less logical storage. This includes actual packed code and
maximum arrays. Memory-bank placement, burst padding, metadata ports, decoder
latency and lifetime of other tensor views remain separate costs.

## Optional lossless tail arena

Dense code 1024 is reserved for an escape. Lossless mode records every discarded
nonzero value and negative zero as an original BF16 word in a separate arena.
A uint32 offset per cell, plus one terminal offset, identifies its tail segment.
All original BF16 bits then reconstruct exactly.

The actual footprint is `44*C + 2*C + 4*(C+1) + 2*T` bytes for `C` cells and
`T` escapes. The reference does not implement a raw-cell bypass. A cell with
eight or more escapes exceeds 64 bytes under its 50-byte dense/header/offset
accounting; the final terminal offset is included in whole-call totals.
Lossless mode can expand and must be compared with strong lossless compressors.

## Boundaries that prevent invalid integration

Quantizer-only mode does **not** preserve original BF16 fallback, stochastic
rounding probabilities, fractional-error observers or transformations performed
before quantization. It cannot silently replace a source used by a VPU or move
quantization across a Winograd transform. A controller that observes discarded
fractional information may choose different future modes even when fixed-grid
integer codes agree. Exact raw consumers require the lossless mode or another
explicitly retained source view. Those views and exceptions are not free.

This component does not choose network precision, prove a final quality bound,
implement a systolic reader or convert CUDA time into device cycles or energy.

## Reproduction on existing native LTX operands

```sh
OPENBLAS_NUM_THREADS=1 python scripts/probe_ltx_source_storage.py \
    --capture "$TASK_NATIVE_CAPTURE" \
    --probe "$TASK_LOCAL_PROBE" \
    --probe-audit "$TASK_LOCAL_AUDIT" \
    --output results/ltx-source-storage
OPENBLAS_NUM_THREADS=1 python scripts/audit_ltx_source_storage.py \
    --evidence results/ltx-source-storage \
    --capture "$TASK_NATIVE_CAPTURE" \
    --output results/ltx-source-storage-audit
```

The independent auditor does not import the codec, probe, Torch or candidate
scale selection. It decodes packed cells through integer byte extraction,
reconstructs lossless source identities, independently prepares containing
scales with exact rational comparisons, and checks all saved code/observer
hashes and counters. Omitting `--capture` checks the saved source identities
without replaying their capture; providing it also compares original row bytes.

The probe stores one lossless packed source container per native call, its
original identity, scale/code identities and all policy counters. It tests
widths 2 through 8 under all three scale formats without another receiving
matrix product, model load or download. Parent trajectory validity and row
sampling remain inherited. The evidence is a local native-input storage and
arithmetic experiment, rather than a changed-model quality evaluation.
