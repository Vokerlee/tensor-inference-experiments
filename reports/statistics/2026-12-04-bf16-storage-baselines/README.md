# Lossless BF16 storage baselines on native LTX rows — 4 December 2026

An uncalibrated shared-exponent-window reference retains sign/mantissa, fourteen
normal exponents relative to a cell maximum, an explicit exponent-zero category,
and byte escapes for other exponents. It preserves all BF16 bits. This combines
established shared-bias/escape components; no codec novelty is claimed.

The input is the [preserved native source capsule](../2026-12-04-bf16-source-storage),
288 sampled calls and 11,796,480 values from one default-sized LTX trajectory.
No checkpoint download, GPU execution or changed-model inference is needed.

| Values per cell | Lossless rank saving | Lossless exponent saving | Mixed-format size oracle saving |
|---|---:|---:|---:|
| 16 | 3.633% | 5.261% | 8.675% |
| 32 | 10.902% | 14.410% | 17.571% |
| 64 | 13.126% | 18.869% | 21.761% |
| 128 | 12.625% | 20.965% | 23.628% |
| 256 | 10.865% | 21.897% | 24.301% |

Saving is relative to the original 23,592,960 BF16 bytes. Exponent sizes are
**actual packed array sizes**, checked against direct native-bit counts and an
independent three-byte/two-code decoder. The rank sizes at each geometry are
independently counted using the existing lossless format rules. Exact maxima,
uint32 per-cell offsets, terminal offsets and escape bytes are included.

The mixed-format column is an optimistic per-cell body selection with a packed
mode bit and a shared indexed body. **That reader/layout is not implemented.**
It is a size opportunity bound, not a result of a functioning mixed codec.
Bank/burst padding, accesses, parsing, switching, latency and energy remain
unmeasured. Larger cells change the complete-cell consumer contract and random
access granularity; their numerical storage gain is not a free hardware gain.

At 32 values per cell, self-attention output sources favor ranks: 21.011% saving
versus 15.604% for exponents. FFN output sources favor exponents: 14.112% versus
8.375%. Exponent escapes cover only 0.0175% and 3.0206% of those respective
source values. Thus aggregate compression and format ranking depend on the
declared operator, source distribution and metadata granularity.

This stronger baseline removes the apparent overall advantage of the first
lossless rank candidate. Lossless storage retains arbitrary later raw/quantized
consumers; the earlier quantizer-only format has a narrower contract. Neither
measurement establishes physical energy savings or a dissertation contribution.

## Reproduce

First restore the parent source capsule using its README. Then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/probe_ltx_storage_baselines.py \
    --evidence results/bf16-source-storage-restored/ltx-source-storage-20261204 \
    --output results/bf16-storage-baselines-replayed
```

The archived report retains all per-call/per-cell-size counts, packed-array
identities and source provenance. The source containers are supplied by the
parent capsule and are not duplicated here. The original CPU run used about
61 MiB peak RSS with zero swaps; CPU execution time is not a hardware timing
measurement. The independent decoder is in the producer script; it imports
neither the candidate decoder nor its bit-unpacking implementation.
