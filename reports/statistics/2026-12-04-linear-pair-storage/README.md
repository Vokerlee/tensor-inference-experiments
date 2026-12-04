# Exact linear precision pairs versus fine-only requantization — 4 December 2026

The [nine-bit source reference](../../../docs/linear-pair-storage.md) preserves
direct INT8 and one chosen lower-width query at the same current maximum.
It uses a fixed table and one carry bit. No candidate decoder floating-point
division is needed to reconstruct the coarse code; scale preparation remains
a separate group-level operation.

An independent exact-rational interval certificate checks all 255 fine codes
for widths 2–7. A finite BF16 screen additionally covers all 31,616 positive
finite maxima with exponent field at least eight, both signs of their 1,024
largest relevant magnitudes and zero: 388,687,104 source/query checks. Smaller
magnitudes have zero fine/coarse codes by the separately audited retention
bound. The screen does not cover smaller positive maximum exponents; the
implementation instead explicitly checks its normal-scale domain.

## Native source comparison

The native replay uses the [existing lossless source capsule](../2026-12-04-bf16-source-storage):
288 sampled LTX calls, 11,796,480 values and one input. All six width pairs match
their direct original-source queries, including an independent byte decoder and
independent rational scale preparation. There are 141,557,760 query values,
counting both fine and coarse queries for each pair.

This exact identity is compared with two cheaper fine-only baselines: a
constant table applying nearest-even rounding to `fine * L / 127`, and FP32
reconstruction/requantization using the same stored maximum. Both baselines
produce identical codes on this corpus.

| Target width | Fine-only codes differing from direct query | Extra source squared error versus direct query |
|---|---:|---:|
| 2 | 0.0138% | 0.0000% |
| 3 | 0.4215% | 0.0531% |
| 4 | 1.5512% | 0.4995% |
| 5 | 2.1822% | 1.1673% |
| 6 | 5.2483% | 7.6241% |
| 7 | 15.4145% | 45.1022% |

These are errors in the source with real `code * scale` reconstruction,
before a BF16 store, receiving matrix multiplication or later network layers.
They are not task-quality or energy measurements. At two bits, changed codes
have the same summed source squared error; equal source norms do not establish
equal receiving errors or error directions.

The paired source occupies 13,363,200 bytes including exact BF16 maximum headers,
versus 23,592,960 BF16 bytes or 11,888,640 fine-only bytes. Exact pair storage is
43.359% smaller than BF16, but 12.403% larger than the cheaper fine-only option.
The small additional INT4 source-error cost of fine-only requantization weakens
the practical case for spending a carry bit solely for exact INT4 codes. The
larger INT6/INT7 differences do not imply those widths benefit a particular
hardware multiplier. Storage, supported arithmetic, controller and quality
must be compared together.

All per-call identities, code-difference counts, source-error sums, baseline
results and rational certificates are retained. The source rows are in the
parent capsule rather than duplicated. No packed-derived tensor arrays need
separate preservation: they are deterministically regenerated from those rows
and checked against recorded identities.

## Reproduce

After restoring the parent source capsule:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/probe_ltx_linear_pair_storage.py \
    --evidence results/bf16-source-storage-restored/ltx-source-storage-20261204 \
    --output results/linear-pair-replayed
```

The native CPU replay peaked at about 76 MiB RSS with zero swaps. Its execution
time is not target hardware time. No model run, added matrix product, changed
quality result, target memory traffic or physical energy result is supplied.
Raw BF16 fallback, arbitrary future regrouping and transforms before quantization
remain unsupported. Appended rounding/residual bits and compact precision
switching are existing ideas; see the format document's prior comparisons.
