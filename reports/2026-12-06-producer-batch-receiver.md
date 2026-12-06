# Faster numerical replay without changing the producer policy

A batched CPU oracle preserves all old producer arithmetic while reducing Python
matrix-call overhead. Across48 frozen SANA operations, all4320 partial records
and4,521,984 FP32 output words match the
[scalar column replay](2026-12-06-producer-column-stream.md) exactly. Logical
issued work stays350,313 vectors; actual software matrix calls total6753.
This is research infrastructure, not an accelerator optimization or novelty claim.

The existing source-grid/common-scale reconciliation and exact trailing-zero
normalization supply rows under each prepared W8 K256/N128 context. Only present
low/high digits with a nonzero weight bank execute INT8 products. Each integer
dot is converted exactly to FP32; radix256 reconstruction precedes the source
power-of-two and prepared-weight scales. The established column inverse preserves
the scalar receiver's group/column association. No matrix product chooses a mode.

Software batches change execution order across independent rows and materialize
M-row inputs/products plus prepared banks. These arrays are numerical workspace,
not extra free hardware SRAM. Source preparation uses the previous vectorized
code-aware oracle; output equivalence does not implement metadata-only headers,
finite-bank source delivery or the target's row-retirement cadence.

Forty-one affected tests include independent INT64 products, signed boundaries,
low/high masks, zeros, K/N tails, scalar partial/output identities and ordered
scaling. The full replay additionally compares every source/code/exponent,
weight, integer, scaled and final identity against the previous recorded proof.
[Commands and complete evidence](statistics/2026-12-06-producer-batch-receiver/README.md)
preserve the pilot and full replay without source/checkpoint/output copies.
Peak RSS is980,092KiB under a1800M/no-swap/two-core scope; no new model is fetched.

The same approximate source/weight policy is preserved. Its original-network
quality remains unproven by this equivalence test. The next gate uses a fresh
matched CPU reference and complete small-resolution decoder forward passes,
starting with the ordinary convolution classes whose memory opportunity survives
the [virtual nearest-source control](2026-12-06-virtual-nearest-source.md).
Collect propagated digit frequencies and image/output fidelity there; do not
extrapolate the frozen-patch1.58 product ratio to a complete decoder.
