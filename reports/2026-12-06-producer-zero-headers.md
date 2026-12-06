# Zero-aware metadata closes one producer readiness obligation

The producer's common scale excludes empty source cells. Its original exponent
metadata alone cannot always identify them: E=0 represents both a zero cell and
some nonzero cells. An explicit ZERO tag now allows the common scale to be
selected without examining source codes. Actual receiving outputs remain
unchanged. This is an enabling format component, not a complete accelerator
schedule or an established independent PhD contribution.

## Information available before transformation

The [composed producer](2026-12-06-joint-producer-winograd.md) chooses a common
power-of-two step for a 4×4 spatial window and up to 256 channels. It considers
only active 128-channel source cells. Taking min/max over every old exponent
would incorrectly include E=0 from empty cells. Across the saved 48 SANA cases,
3084 of 79,488 cells are empty. Ignoring this distinction changes 90 of 4864
common window/K headers, with a largest step increase of two bits.

The new quantizer emits signed I16 metadata with reserved ZERO=-32768; active
exponents lie in the separately checked range [-1000, 1000]. The current-cell
maximum already used for quantization supplies the zero predicate. Codes and
semantic exponents remain identical to the existing pixel128 producer.
Metadata-only acquisition accepts tags and channel count, with no code pointer.
The new header payload is 158,976 B, equal to the old *declared I16* metadata
budget. The software semantic exponent reference remains I32. This is an
explicit proposed format, not a claim that the original physical I16 packet
writer, decoder, bank layout or logic cost has been implemented.

## Actual products and independent checks

The one-case pilot and full 48-case replay execute INT8/INT32 products,
row-paired FP32 reconstruction, source and weight scales, and the six-plane
inverse. They compare every saved partial and output identity to the previous
composition:

| Full replay quantity | Old | Tagged headers |
|---|---:|---:|
|Final FP32 output words|4,521,984|identical|
|Integer/scaled leaves|4320|identical|
|Actual receiving products|350,313|350,313|
|Code examinations for common-header acquisition|65,536,000|0|
|Metadata-cell examinations for common-header acquisition|524,288|524,288|

Counts include repeated output-panel visits. Offline validation still examines
source codes; that work is not represented as a deployed controller operation.
Alignment, transform source reads, OR/CTZ, digit splitting, the possible second
product and the fixed FP32 output interface remain charged. Removed code
examinations are not measured physical bytes, cycles or energy savings.

An independent audit reconstructs expected source codes/exponents, active tags
and every common grid through separate source-side oracles. It checks recorded
receiving hashes against the bound prior report without replaying those products.
Twenty-three affected tests include the ambiguous-E counterexample, zero cells,
tails and rejection of the old code-scanning header helper in tagged mode.
The [complete evidence capsule](statistics/2026-12-06-producer-zero-headers/README.md)
preserves all results, source provenance, commands and logs, including preliminary
screen provenance limitations.

## What remains open

The [finite-window feeder](2026-12-05-finite-window-feeder.md) modeled delivery of
source descriptors with cache lookup/delivery free. It did not establish actual
matrix issue or this zero-aware common-scale rule. The ZERO header closes one
information-readiness condition; it does not turn that source-read inventory
into an end-to-end throughput proof. Physical tagging, packing, metadata ports,
common-header storage and source delivery must still be paid for.

The next comparison must also respect loop order. Window-first source reuse and
weight-context-first receiving order can have different cache requirements.
Stored source packing and receiving K width are independent: raw BF16 input can
feed a transformed INT8 K256 product. Comparing it with a raw K128 source model
without this distinction would mix two effects. No whole-network quality,
hardware energy or novelty claim follows from this component alone.
