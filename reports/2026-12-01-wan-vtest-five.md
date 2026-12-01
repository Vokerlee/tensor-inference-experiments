# Fixed-precision five-product video replay: vtest

Three complete Wan2.2 VAE replays compare the known two-tap identity plus
an unchanged third tap against direct A8/W7 arithmetic. Runtime difference
range guards do not lower activation precision or compute a candidate GEMM.
The direct comparator also reuses identical code vectors for the same weight,
including when their reconstruction scales differ.

| K order / execution | PSNR vs native BF16, dB | Issued partial vectors | Direct code-reuse comparator |
|---|---:|---:|---:|
| channel-major / auto | 45.074908 | 119,238,751 | 128,311,296 |
| tap-major / auto | 45.214077 | 117,130,924 | 125,496,432 |
| tap-major / direct | 45.214077 | 125,496,432 | 125,496,432 |

All three complete raw and image arrays reproduce their original matched
A8/W7 references byte for byte. Tap-major auto and new tap-major direct are
also byte-identical. This preserves the existing quantized result; it does
not establish equality with native BF16 inference. Reconstruction PSNR is
not a task-level perceptual or semantic metric.

Five-product preparation stores the three original weight planes and one
shared sum. W7 guarantees that the two-weight sum fits symmetric INT8.
Current reference weights, differences and output queues still need data
movement, compaction and reconstruction. These counts do not measure their
cost. Native odd temporal tails remain direct. Numerical source36c94505 is
retained by remote snapshot `snapshot/wan-five-product-video-2026-12-01`.

## Reproducible evidence

[Reports and complete arrays/logs](statistics/2026-12-01-wan-vtest-five),
[cases](2026-12-01-wan-vtest-five-cases.csv), [byte contrasts](2026-12-01-wan-vtest-five-contrasts.csv),
[per-call geometry ledger](2026-12-01-wan-vtest-five-layers.csv), [audit](2026-12-01-wan-vtest-five-summary.json).
All indexed archive objects were hash-verified and restored into a fresh
directory before the independent array, geometry and source-provenance audit.

```sh
.venv/bin/python scripts/report_temporal_paths.py \
    --archive reports/statistics/2026-12-01-wan-vtest-five \
    --reference-archive reports/statistics/2026-12-01-wan-vtest-producer-source-tap-raw \
    --capture-archive reports/statistics/2026-12-01-wan-heldout-baselines \
    --output results/2026-12-01-wan-vtest-five-recheck
```

Proposed INT8 K256/N128 is distinct from the existing FP8 mode. Source format
counts describe one padded native-call source, not a persistent graph cache.
Raw BF16 vector/skip users remain in the Torch reference. Extra prepared
weights, setup, source transforms, output fan-out, bank conflicts and ports
remain unpriced. No CUDA time is interpreted as accelerator cycles or energy.
