# Signless sparse extension preserves A9/S8 with a single product path

All 48 frozen operators reproduce the earlier adaptive A9/S8 integer and final
FP32 identities when each product is formed from an I8 LOW product and an
upper-byte correction. Actual serialized packets need only overflow positions,
not separate correction signs. This supplies a useful single-pass reference;
it does not establish a new PE or a hardware-energy advantage. In particular,
a gated native-nine-bit multiplier can implement the same arithmetic and use
the same compressed packets.

## Restricted arithmetic and actual packet implementation

The activation code is restricted to [-255, 255], excluding -256. Its balanced
radix256 LOW is signed I8; a nonzero HIGH is +1 or -1 and has the opposite sign
to LOW. Thus an overflow flag and LOW determine the complete code. For a signed
I8 weight, the complete product fits I16: its absolute value is at most 32640.
Only the upper byte of the ordinary I8 product needs modification, followed by
signed-I16 interpretation and I32 accumulation. The K256 integer sum remains
below 2^24 in absolute value, preserving the existing FP32 output conversion.

`sparse_sign_extension.py` actually performs this byte repair; it does not
multiply a reconstructed wide code in place of it. Broadcast NumPy products
are evaluated in blocks of at most eight rows, K256 and N128. This is offline
reference scratch, not proposed PE registers or a hardware schedule.

A source row is serialized into K LOW bytes and a separate header containing
an FP32 little-endian step, one count byte and sorted U8 overflow indices.
With at most eight indices, the header has 5–13 bytes. Its parser consumes the
indices in one forward K scan. There are no HIGH sign bytes. Malformed counts,
index order, duplicates, trailing bytes, nonnormal scales and the excluded
overflow-with-zero-LOW case have explicit checks.

All 130,816 activation/weight pairs in the supported domains pass an exhaustive
direct-product test. Directed tests also cover degree 0–8, endpoint indices,
negative weights including -128, K/N tails and unsigned-eight-bit equivalence
for a one-sided range. Native unsigned activation arithmetic remains an
essential stronger comparator where its range is sufficient.

## Actual frozen replay, with unchanged quality

The old global S8 selector, source scales, prepared W8 codes, ordered K sums,
inverse and bias are retained. Packets are serialized and independently decoded
for every source row. Every repaired integer output matches both a direct
binary64 dot and the historical identity. All final outputs and per-region
errors also match. Therefore the output relative L2 remains
0.01416474/0.01387586 for the two inputs: this experiment changes representation
and product execution, not the quantization policy or its quality.

| Quantity | Input 0 | Input 1 |
|---|---:|---:|
| Source rows | 38912 | 38912 |
| Source LOW payload bytes | 8945664 | 8945664 |
| Source header bytes, scale included | 266533 | 268412 |
| Active LOW matrix vectors | 110912 | 110912 |
| Padded LOW bytes, repeated per N panel | 28393472 | 28393472 |
| Header bytes, repeated per active N panel | 812898 | 819903 |
| Nonzero-weight repaired products | 32603602 | 33488479 |

Source rows include zeros and K tails; array counts skip all-zero LOW rows and
weight panels according to the existing control. The source serialization and
repeated padded array transfers are separate ledgers. Repaired products are
arithmetic opportunities in resident-weight PEs, not extra full matrix passes
or VPU weight-row reads. They still require physical correction logic.

## Fair transport and arithmetic controls limit the claim

At a padded K256 interface, the same active codes occupy 288 bytes per vector
if packed uniformly as nine-bit values. A stronger mixed-eight/nine-bit format
uses 256 bytes where no overflow occurs and 288 otherwise. Including four scale
bytes for uniform native9, or four scale bytes plus one mode byte for mixed
native8/9, gives the following logical comparisons.

| Padded repeated payload plus declared headers | Input 0 bytes | Input 1 bytes |
|---|---:|---:|
| Signless sparse packet | 29206370 | 29213375 |
| Uniform packed native9, same codes | 32386304 | 32386304 |
| Mixed packed native8/9, same codes | 30824256 | 30869216 |

The packet reduces these byte counts by 9.82%/9.80% against uniform native9
and 5.25%/5.36% against mixed native8/9. These gains depend on the declared
headers, padding and order. They are not a physical bandwidth or energy result.
A native9 core using the very same sparse input packet has the same transport
count and removes this apparent distinction entirely.

The existing 256-byte data interface cannot carry 256 nine-bit values in one
transaction. It also cannot carry a full 256-byte LOW row and a nonempty header
in one transaction without a side channel. With isolated row transactions and
no packing across rows, both packets and packed native9 require a second
transaction. An auxiliary metadata lane or buffered inter-row packing therefore
needs its own finite service and storage analysis. Decoding also expands flags
to as many as 256 additional bits at a parallel array boundary; short stored
metadata does not eliminate internal wiring/fanout costs.

This two-transaction example applies to a full K256 row. For a logical K tail,
metadata can instead occupy known padded positions when `K + header_bytes <=
256`, provided a frontend extracts it and preserves padding semantics. Compact
native9 can also fit when `ceil(9*K/8) + 4 <= 256`. These stronger tail controls
need explicit framing and decoding; the padded transfer ledger above must not
be interpreted as a proof that every short row needs a second transaction.
Scale delivery must also be charged for an ordinary dynamically scaled A8
baseline; an in-band scale can cross the same boundary. Existing scale/control
ports and extra overflow metadata should therefore be modeled separately.

A separate upper-byte adder in every PE can increase area and critical path.
Integrating a gated extra partial-product row can be ordinary native9 arithmetic,
rather than a distinct accelerator invention. Existing
[Bit Fusion](https://arxiv.org/abs/1712.01507v2) provides signedness/width
composition; the [sparse-outlier hardware disclosure](https://patents.google.com/patent/EP4394660A1/en)
already describes narrow LOW products, shared HIGH correction and residue
buffering. Those are necessary comparisons, not evidence that all variants
are equivalent or that our specific design is novel.

## Independent checks and retained evidence

The independent auditor imports none of the new packet/parser, repair or cost
functions. It parses saved header bytes separately, recomputes scalar row/panel
counts and uses native-wide direct dots with the established FP32 retirement.
Across all 48 operators it checks 17,891,328 source values, 534,945 header bytes,
35,389,440 integer outputs and 4,521,984 final values. Shared old encoders,
capture loaders and inverse conventions are explicitly bound to history.
All 71 affected tests pass.

The [capsule](statistics/2026-12-06-sparse-sign-extension/index.json) contains
both full reports, 48 compact numeric containers with actual headers/degrees/
per-region errors, complete aggregate counters, logs and reproduction commands.
Checkpoints, LOW operands and full outputs are not duplicated. Actual execution
times are host measurements and do not estimate target hardware performance.
Two development inputs and frozen operators do not establish changed-network
quality or cross-model robustness. The outcome is a verified stronger execution
control and its practical limits, rather than a selected dissertation topic.
