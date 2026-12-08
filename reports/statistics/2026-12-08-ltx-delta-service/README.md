# Finite LTX source-decoding sensitivity

[Index](index.json) preserves the complete twenty-four-case model with all call
totals and first-cohort dependency traces. [Evidence](evidence.json) records
9,216 independently reconstructed graph timestamps, resource limits and the
distinction between input-code repetition and optional result reuse.

The `source` directory preserves the executed public-scope prototype and
independent graph/archival verifier. Dependencies come from the recorded clean
experiment commit. Reproduction requires the group-control JSON restored from
the [code-delta capsule](../2026-12-08-ltx-code-deltas/README.md), no model weights.
Run the prototype and verifier with `scripts` on `PYTHONPATH`, respecting their
immutable output paths and standard resource limits.

Rates, ports, finite slots and omitted services are explicit assumptions.
Hypothetical 1/5/10 backend ratios are not measured chip or photonic timings.
Array inputs/outputs and all ordinary row products remain unchanged. The model
does not establish SRAM geometry, energy, decoder circuit feasibility or network
quality. All unfavorable cases are retained.

[Interpretation](../../2026-12-08-ltx-delta-service.md).
