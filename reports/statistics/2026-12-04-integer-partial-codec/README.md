# Lossless integer partial-vector storage

This capsule preserves the earlier twelve-call integer arithmetic capture,
its independent split-dot/ordered-scan audit, full width histograms, an initial
codec replay and the portable final replay with every vector width/exponent.
All five campaigns are complete. Existing NPZ attachments are hardlinked into
the capsule rather than copied. Checkpoints are not included.

The parent arithmetic uses four transformer receivers, three sampled native
invocations each, and RNE plus one stochastic-rounding variant. The variants
are not independent model samples. Its integer products, scales and reference
arithmetic are fixed. The final replay source is public `4b6362d7`; codec
source is public `0e75b758`.

The original numerical producer and independent auditor are retained as
byte-preserved provenance source artifacts. Their historical launch paths
are not portable entry points; the new consumer below runs directly against
the archived partials without a model or checkpoint download. The original
checkpoint identities and transitive capture hashes remain in the parent
report. This does not claim that all earlier model-generation dependencies
are included in this capsule.

```sh
.venv/bin/python scripts/probe_integer_partial_codec.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --output results/reproduced-partial-codec
.venv/bin/python scripts/verify_evidence_git.py --repository . --revision HEAD \
    --prefix reports/statistics/2026-12-04-integer-partial-codec
```

The replay checks 122,880 vectors, 15,728,640 integers, every FP32 rescaled
partial, ascending-K FP32 sums and BF16 bias stores byte for byte. It does not
validate a physical encoder, a changed full network, bank transactions or
energy. Fixed INT24 is the stronger baseline; encoded per-vector metadata,
stream framing and 64-byte-alignment sensitivity are reported separately.
