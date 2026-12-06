# Batched numerical producer receiver, unchanged frozen arithmetic

[Index](index.json) contains the one-operator pilot and complete48-operator
replay. [Evidence](evidence.json) binds all four command/log attachments.
The replay preserves all4320 scalar-receiver partial records and4,521,984 final
FP32 words. Logical issued work remains350,313 vectors:221,824 low and128,489
high. Software matrix calls fall to6753 through row batching.

At clean source `2c426df5827d0910e725e89baac61dbd5c7aac47`, with old hash-bound
reports/inputs and cached checkpoint present, use a fresh destination:

```sh
.venv/bin/python scripts/probe_producer_batch_receiver.py --reference results/producer-column-full48-20261206/report.json --output results/producer-batch-full48-20261206
```

Recorded commands cap memory at1800M, disable swap, allow two CPU cores and
keep model access offline. Peak recorded RSS is980,092KiB. The runner compares
all source/dot/retirement/output identities and logical row/inverse work, rather
than using a tolerance on a final aggregate metric. Forty-one affected tests
include independent INT64 dots, row masks, tails, zeros and scalar composition.

Materialized source rows, prepared banks and M-row products are numerical oracle
workspace. The source frontend is the established vectorized code-aware oracle;
semantic equality with tagged headers is not implementation of their hardware
acquisition. This work preserves the existing approximate numerical contract;
it does not establish original-network quality, new target SRAM, issue cadence,
physical energy or a new quantization algorithm. CPU duration is host tooling
performance, never target-chip latency. No new model/tensor copies are included.
