# BF16 is an exact raw-source control on the current frozen activations

All10063872 saved source values across48 SANA operators/two captures are exactly
representable in BF16. Every checked FP32 word has zero low16 bits; signed zero
is preserved. All79488 producer128 cells pass, including channel tails.

The saved arrays occupy40255488 logical FP32 bytes; the same values need
20127744 BF16 bytes. These counts include sampled overlapping patches and
must not be treated as unique image traffic or whole-model live storage.
There is no BF16 rounding intervention or quality change in this check.

A raw-source storage comparison for these inputs must therefore include a
lossless two-byte BF16 control. This does not shrink FP32 transform intermediates
or result buffers automatically. Producer byte codes, per-cell range headers,
transform precision, post-transform quantization, source rereads, DMA/banks and
weight/result lifetime remain separate costs. No whole-system energy conclusion
follows from halving the host array element size.

The [complete evidence](statistics/2026-12-06-frozen-source-storage/README.md)
preserves input/capture hashes, per-operator eligibility, exponent histograms
and successful bounded process state. Sourceb493af90 was clean/public; the
reader loads no model/weights and peaks at95208KiB host RSS. Two tests cover
signed zero, exact/nonexact mantissas and producer-channel tails.

At that source with the old captured inputs available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_frozen_source_storage.py --work results/spatial-winograd-digits-20261205/report.json --output results/frozen-source-storage-20261206
```

Use a fresh destination and recorded limits. This preflight validates a storage
assumption needed by the next finite-memory comparison; it is not an implemented
source codec or a new inference result.
