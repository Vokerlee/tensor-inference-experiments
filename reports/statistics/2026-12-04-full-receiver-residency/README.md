# Observed native receiver geometry and conditional residency traces

The complete profile contains 384 placement/staging/scale-location/replacement
cases with 91 deduplicated reference and physical-slot arrays. Source:
`c2f81d1958fd7b26a3e1970d14da78a0dff97a5f`.

The original native capture metadata is preserved byte-for-byte, SHA256
`a11e56e4e4f25c4ac67c90fa3aff9b37b0b95c552ba21c069f119970e4ea2ce5`.
It records 288 receiver calls at three steps across 48 blocks, with full
input shapes (2,7392,4096)/(2,7392,16384) and output (2,7392,4096).
The numerical arithmetic parent selects 12 calls and four rows per call;
no full-row codec coverage is inferred from those samples.

Only the original capture's report is included here, not all its referenced
activation/weight arrays or complete native-generation outputs. This is
sufficient for this shape-only profile, which loads no neural-network data.
Its capture hash is required to match the separately preserved
[integer arithmetic parent](../2026-12-04-integer-partial-codec/README.md).
The smaller nine-frame capture is a different dataset and must not substitute
for this native input.

```sh
.venv/bin/python scripts/profile_matmul_residency.py \
    --capture reports/statistics/2026-12-04-full-receiver-residency/ltx-realistic-native-projections-20261202 \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --result-bytes 2097152 --argument-bytes 2097152 \
    --output results/reproduced-full-residency
```

This counterfactual INT8 mapping assumes one active weight-stationary array
context and ordered K256/N128 blocks. It separates backing-to-argument
fetches from argument-to-array programming, result SRAM feedback and dedicated
accumulator accesses. The native generation used BF16. No quantized complete
network, target-cycle or energy result is claimed. MIN is a known miss bound;
slot replay and exhaustive small dynamic-programming tests check its use.
