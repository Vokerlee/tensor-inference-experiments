# Scalar witnesses and source-free copied views

Frozen source `2a7412ad12a1840b4c076517086f85fead410529`, tag
`research/scalar-witness-source-20261214`.
[First successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49206861403).
Eight interface contracts and the independent audit passed on the first attempt.
No local numerical execution, neural models or extra packages were used.

## Checked numerical property

For a finite BF16 source and a fixed positive absolute tolerance, the candidate
uses integer interval endpoints, XOR, leading-bit selection and a shift to
construct a source-close scalar witness. Its significant precision and trailing
binary exponent encode the original tolerance-qualified precision/grid fields.
There is no candidate grid-error or precision-search loop. Source normalization,
tolerance alignment and parent framing remain additional work; the small integer
body is not a one-cycle or low-energy hardware measurement.

The audit covers all **16,384 normalized odd-mantissa/allowance pairs**, 20
full 128-value source fixtures, 19 encoded parents and one initial FP8 refusal.
It checks **96 copied-view profiles and 1,106 finite target queries**, including
duplicates and a cross-parent gather. The new state admits 564 queries; the
older nearest-group state admits 544 under the **same exact conversion/clipping
and original-parent range guard**. All old admissions remain available. The
20 additional admissions concern these constructed fixtures and this query menu;
they do not estimate prevalence or performance in neural networks.

The independent auditor checks raw BF16 values, direct precision/grid distances,
enumerated interval representatives, exact parent bytes, original-view fields,
all decisions and every emitted source error. It imports older bitfield oracles,
not the new candidate or producer. Six prescribed corruptions are rejected:
scalar value, precision, failure exponent, parent payload, missing view and
target output. This is evidence validation, not runtime authentication.

## Important range boundary

The copied-view API receives only retained state and coordinate bindings. It
requires the target range to cover the original maxima of referenced parents.
This conservative guard is intentional: precision/grid witnesses do not recover
all original finite-range information. Two different sources in the retained
range counterexample have identical new states but different true clipping
admissibility. The gate preserves and verifies that distinction.

Original scalar acquisition traces appear only in the evidence; the encoder
returns native bytes, common header/frame and source/version bindings. It does
not retain the original tensor or per-value traces in the encoded state.
Output zero signs are identified. Native casts/MACs, flush-to-zero, GEMM results,
task quality, adaptive-policy fidelity, timing and energy were not tested.
The general proofs are not machine checked.

## Complete evidence

- [evidence.zip](evidence.zip): all inputs, scalar outputs, source words,
  parent states, query decisions, native output bytes, errors and independent
  answers. Eight members; 209,735 compressed bytes / 3,576,684 raw bytes;
  SHA256 `e050f80f3e9bf688ad1ad93cd56c39e67029a9264ebe4c03bfa261008cdd3740`.
- [manifest.json](manifest.json): source/tag/run/job binding, ten dependency
  hashes, member hashes, audit scope and verification resources.
- [hosted.log.gz](hosted.log.gz): complete hosted log including the full capsule.

The pinned sparse
[`scalar-witnesses.yml`](../../../.github/workflows/scalar-witnesses.yml)
runs Python 3.12.16 on bounded standard hosted CPU without caches or artifacts.
CPU wall times 0.77/1.86/7.35 seconds and peak RSS 27,768/24,488/56,080 KiB
describe verification only. The normalized integer domain does not by itself
test every raw BF16 normalization, native instruction or mathematical extension.
