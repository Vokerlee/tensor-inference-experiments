# Calibration-free BF16 exponent-window reference

This lossless baseline retains the sign and seven mantissa bits of every finite
BF16 value. A four-bit category encodes normal exponents at offsets 0–13 below
the cell maximum exponent, exponent zero, or an explicit exponent-byte escape.
Both zero signs and subnormals are preserved. No offline histogram is needed.

Each cell stores its exact positive BF16 maximum in two bytes. A uint32 escape
offset is stored per cell, followed by one terminal offset. Actual arrays use
`12G/8 + 6 + T` bytes per cell of `G` values with `T` escapes, plus the single
four-byte terminal offset per encoded call. No raw bypass exists; expansion is
possible. Supported cell sizes are 16, 32, 64, 128 and 256 values on aligned rows.

The implementation is in `scripts/bf16_exponent_storage.py`; it is a NumPy
experimental reference. Tests cover every finite signed BF16 pattern in bounded
batches, extreme exponents, subnormals, negative zero and malformed tail metadata.
The [native-row comparison](../reports/statistics/2026-12-04-bf16-storage-baselines)
adds independent byte extraction and directly counted footprint checks.

This combines established shared-exponent/bias and escape coding. It is not a
reproduction or performance comparison against the full SplitZip or Block
Minifloat systems. Unlike a calibrated exponent dictionary, its categories are
derived from the current cell maximum. This distinction alone does not establish
novelty. No bank layout, parallel decoder, target cycle count or energy model is
implemented. Cell geometry must agree with the intended consumer's access rules.
