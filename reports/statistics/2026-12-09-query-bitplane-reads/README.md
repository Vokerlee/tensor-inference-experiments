# Query-conditioned bitplane read evidence

This capsule contains all 48 operator diagnostics from two previously public
SANA decoder captures. It reuses their original 6×6 BF16-valued source patches;
no model, weights or new activation capture is required.

`manifest.json` binds the ZIP, every member, the source commit and script hashes,
and the preceding convolution-query manifest. The ZIP retains:

- All source-atom IDs and BF16 maximum headers.
- Packed uncertain-lane and POT halfway-tie masks for every query.
- Separate per-query header, coarse, fine, raw and packed-stream line counts.
- Per-patch unions across all windows and K groups, including the requested
  fine-byte masks. Overlapping patches are not merged.
- All totals, source storage bytes and resource profiles. The initial packaging
  attempt failed because the published Git object had not yet been fetched;
  its resource record remains included. No numerical comparison failed.

No activation arrays are duplicated here. Their tracked paths and SHA-256
identities are in `report.json` inside the ZIP and the parent manifest.

## Independent audit

With the existing pinned NumPy environment, run from the repository root:

```sh
python reports/statistics/2026-12-09-query-bitplane-reads/audit.py
```

The audit imports neither the producer nor Torch. It independently constructs
the windows, endpoints, POT scales, continuation bits and source-byte addresses;
checks every code result, mask and count; and compares every retained array.
It deduplicates row-tagged line identities rather than the producer's per-row
sorted transitions. The complete audit covers 40,255,488 scalar queries and
9,190 arrays. Tests of converter endpoints concern the declared frozen monotone
quantizer; they do not justify probing an observer whose state changes.

## Producer replay

Use the source revision recorded in `manifest.json`:

```sh
python scripts/probe_query_bitplane_reads.py \
    --input-manifest reports/statistics/2026-12-09-late-convolution-query/manifest.json \
    --output results/query-bitplane-read-replay
```

All actual runs used a 3 GiB memory cap, 2560 MiB high watermark, no swap,
two CPU equivalents, offline model access and a live host-space guard. Preserve
those limits for local replay. No new dependency pin or model download is needed.

## Interpretation boundary

Each separately named allocation begins at a transfer-aligned address. Transfer
units are explicit 2, 16, 32, 64 and 256-byte scenarios, not measured bank widths.
The `high` stream counts an eight-bit field in each alternative representation;
it does not imply that different representations share the same stored bytes.
Cold counts assume no reuse between queries. Patch unions assume perfect
retention of requested lines and are an optimistic bound, not a cache design.
All eleven source bits are still written and retained in the split scheme.
Raw without cached maxima derives its query maximum from the loaded values;
raw with headers is a separate alternative. Early INT8 and POT9 have different
query semantics from late arbitrary-scale INT8. This experiment establishes
neither task quality nor accelerator energy, timing or an actual memory schedule.
