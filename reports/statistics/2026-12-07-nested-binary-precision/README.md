# Shared binary precision: frozen-source quality gate — 2026-12-07

[index.json](index.json) contains the six-case48-operator screen, an independent
direct-rounding/dense-integer audit, and aggregate/per-capture summary.
[evidence.json](evidence.json) binds compact exponent/query identities, every
regional error, source/command state, resource logs, aggregation code and47-test
log. Original source patches, checkpoints and weights are not copied.

Numerical source: `1429eaf170170caf0472f66864f7d22610262c25`.
Independent auditor: `65d5f619c4166d99a9c321bea5be191a6a578c68`.
The audit revisits53673984 source values across the three binary policies
and106168320 integer intermediate outputs, reconstructing every final binary
operator result. Historical FP32 transforms, W8 preparation and retirement
conventions are shared; the new encoder, selector and sparse receiver are not.

All six declared cases and inherited affine/hybrid comparisons remain saved.
The [result](../../2026-12-07-nested-binary-precision.md) distinguishes pooled
error from individual operators and logical representation from chip costs.
Peak process RSS is870492 KiB under1000M, no swap and two CPU cores.
