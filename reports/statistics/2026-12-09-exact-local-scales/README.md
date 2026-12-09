# Exact scale absorption and historical POT controls

This capsule preserves all 48 source-only operator diagnostics, 159,232 query
groups and 40,255,488 repeated scalar queries. The source population is the
same 10,063,872 BF16 values already published in the earlier SANA convolution
captures. No activation source, checkpoint or weight is copied here.

`manifest.json` pins public source `b81b3561c9be4f1f9a74ccdd0c7a3e10e14b61eb`,
all source-file hashes, the parent manifest and every ZIP member. The archive
contains all 48 NPZ files, full report, numerical summary and resource logs.
The initial private gate has a separately retained source and complete local
statistics; 1,866 of its arrays match the public linear replay exactly.

The independent audit imports no producer modules or Torch. It reads the
previously published source patches, reconstructs all query groups and checks
every width, active-scale run, per-query source error and logical payload.
An exhaustive interval dynamic program checks the producer's greedy partition
counts. Independent integer continuation arithmetic verifies the historical
POT codec's query results and plain-eight-bit differences.

```sh
python reports/statistics/2026-12-09-exact-local-scales/audit.py
```

Repeat the producer from the pinned clean source with the existing package
versions in the repository requirements:

```sh
python scripts/probe_exact_local_scales.py \
    --input-manifest reports/statistics/2026-12-09-late-convolution-query/manifest.json \
    --output results/exact-local-scales-replay
```

No model download or historical results-directory restoration is needed.
The original jobs used MemoryMax 3 GiB, MemoryHigh 2560 MiB, swap disabled
and two CPUs. The complete-source audit took approximately 35 seconds in
that environment; this is audit duration, not accelerator timing.

Two failed audit logs are retained. The recomputed per-query error arrays
already matched exactly, but reducing identical entries in Fortran versus C
memory order changed one total from 1129.307018899541 to 1129.3070188995412.
The corrected audit checks the independently computed entries in the layout
retained by NPZ before the final NumPy sum. No producer data or tolerance was
changed. This does not imply a network-level accuracy effect.

Algebraic scale absorption is separate from finite dot-product/retirement
equality. Source error, required integer width, partition count and stored
bytes are not task quality, hardware instructions or device energy.
