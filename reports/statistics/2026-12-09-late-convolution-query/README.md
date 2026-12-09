# Late convolution query evidence

This capsule contains every diagnostic array for 48 frozen operators: two
capture sets of 24 SANA decoder convolutions, with sixteen preserved 6x6 source
patches each. It adds no model, checkpoint or duplicate activation archive.
The sixteen valid 3x3 windows of each patch produce 40,255,488 scalar queries.
Overlapping sampled regions are not unique full-image source pixels.

`evidence.zip` preserves the report, all 48 per-operator NPZ files, a numerical
summary and resource logs, including three corrected launcher/path failures.
`manifest.json` hashes every member, pins public execution source
`87bdbd200b7138abde7bc9a76c5b85b2c13b0c41`, and maps source archives to the
earlier tracked statistics folders already present in this repository.

The independent audit imports no producer modules. It reads those original
patches and repeats every numerical query, early-rounding comparison, SSE,
source-header maximum, scale-run count, lossless price and alignment count.
An independent 2D tap-mask calculation checks the border-aware whole-layer
geometry. It does not replay actual bit packing, model outputs or hardware.
Actual packing has separate earlier BF16 serializer tests and evidence.

```sh
python reports/statistics/2026-12-09-late-convolution-query/audit.py
```

To repeat the producer on a fresh checkout, expose the existing tracked
captures at their historical locations using links, without copying arrays:

```sh
mkdir -p results
for split in discovery followup; do
    capture_name="sana-${split}-common-winograd-observer-20261202"
    capture_dir="reports/statistics/2026-12-02-sana-${split}-common-winograd-observer/$capture_name"
    mkdir "results/$capture_name"
    gzip -dc "$capture_dir/report.json.gz" > "results/$capture_name/report.json"
    ln -s "$PWD/$capture_dir/"*.npz "results/$capture_name/"
done
python scripts/probe_late_convolution_queries.py \
    --parent reports/statistics/2026-12-05-spatial-affine-winograd/spatial-affine-winograd-20261205/report.json.gz \
    --output results/late-convolution-query-replay
```

Restore these small reports and create links only when the historical results
directories are absent; retain existing local captures.
Use the pinned source and committed clean worktree for source provenance.
The original execution used the existing pinned NumPy/Python environment,
MemoryMax 3 GiB, MemoryHigh 2560 MiB, swap disabled and two CPUs; logs retain
actual resource receipts. No new dependency is required.
