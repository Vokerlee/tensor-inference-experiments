# Source rounding and bus-invert statistics

[Index](index.json) contains both complete campaign payloads. Version 1 measures
FP32-rounded scalar reconstruction; final version 2 uses FP64 reconstruction and
separates raw-rounding state/popcounts from the additional bus encoder. Encoded
and decoded transition records match across all 630 policy/family pairs.

[Evidence](evidence.json) binds verbatim prototypes, historical dependencies,
resource records and the independent bitstring/finite-choice check in `source`.
The check proves local group-choice optimality under the declared candidates
and preceding state, not temporal optimality or neural quality.

The preserved prototypes use their original capture paths and immutable output
directories. Reproduction requires the hash-bound prior captures and `scripts`
on `PYTHONPATH`, under the standard resource limits. No new model is needed.
They are exploratory scripts, not a deployed codec or a general inference CLI.

The stored `conditional_wire_bounds` explicitly requires equal energy per
counted transition and an unaffected baseline elsewhere, before positive
controller/metadata/decode costs. No affected energy fraction is measured.

[Interpretation](../../2026-12-08-switching-aware-rounding.md).
