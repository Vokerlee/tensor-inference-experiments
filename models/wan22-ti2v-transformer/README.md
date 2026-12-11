# Wan2.2 TI2V transformer: saved conditioning and linear geometry

[Static operator boundaries](../../reports/2026-12-11-static-operator-scope.md)
record Q/K RMSNorm and the first FFN projection/tanh-GELU boundary in the
installed source, separately from this card's retained shape-only evidence.

This card concerns the denoiser, separately from the
[decoder](../wan22-ti2v-decoder/README.md).

- Checkpoint/configuration: `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, revision
  `b8fff7315c768468a5333511427288870b2e9635`.
- Recorded input: latent shape `(1, 48, 3, 16, 16)`, 512 text tokens.
- Evidence: existing meta-device geometry; pretrained weights were not loaded.
- Scope: all recorded denoiser Linear calls, not full-resolution video energy.

The [weight-reuse screen](../../reports/2026-12-09-weight-reuse-opportunity.md)
finds three M <= 4 linear calls: 1.3378% of linear weight elements and
0.005763% of denoiser MACs. Their BF16 weights total 133,693,440 bytes under
a one-read-per-call ledger. This is not a measured transfer volume.

Four compatible requests save 11.8614% of the declared resident-panel payload
in this small shape case. The logical tensor ledger uses a different
denominator. Buffer lifetimes, actual transactions, request arrival, cache
eligibility, numerical behavior and energy remain unmeasured. Complete
operation records and independent replay are linked from the report.
