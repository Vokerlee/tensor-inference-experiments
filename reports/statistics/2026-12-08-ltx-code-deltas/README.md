# Contiguous LTX code differences and strong lossless controls

[Index](index.json) contains four complete compressed statistical payloads:
the 32-token gate, all 128 tokens per CFG branch, the sixteen-value group
control, and independent scalar/byte validation. Every measured row mode and
range histogram is retained, including unfavorable calls.

[Evidence](evidence.json) binds twelve existing input archives, all executed
prototype hashes, historical dependencies, resource profiles, role summaries
and explicit incremental-cost assumptions. The `source` directory preserves
the prototypes and independent bitstream verifier verbatim.

The executed group-control payload reserves three-bit modes on both sides.
`minimal_mode_repricing` additionally prices a stronger four-mode raw baseline
using two bits. ZERO values remain representable through PACKED and negative
repeats through ordinary raw formats; neither case occurs in this sample.
The candidate needs three bits. The final increment is 3,688,352 bytes, 14.77%,
over that smaller baseline. The original measurements remain unchanged.

Validation recounts all 122,880 group-control rows, checks 61,440 actual
container roundtrips and 22 boundary cases, and rejects 66 malformed containers.
The original chosen integer codes are preserved; no changed-network quality,
physical SRAM traffic, array cycles or energy is measured.

Reproduction needs the hash-bound existing `ltx-contiguous-*-20261207` input
archives, the historical script dependencies and `scripts` on `PYTHONPATH`.
Run the preserved source screen with `--tokens 32`, then `--tokens 128`, the
group control, the independent verifier and the final mode repricing in that
order. Output paths are immutable. Repricing also expects this capsule's
evidence layout. No model weights, new capture or tensor-output archive is needed.

[Interpretation](../../2026-12-08-ltx-code-deltas.md).

