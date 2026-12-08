# Saved spatial source-demand envelopes

Three complete compressed reports retain 14,400 calls and 1,440 scenario
aggregates from the existing 200-input joint-precision campaign. No inference,
model download, calibration, new product or output tensor was generated.

- [Index](index.json): compressed/decoded hashes and original paths.
- [Evidence](evidence.json): historical source hashes, resource limits and checks.
- [Profile](results/spatial-source-envelopes-20261208/report.json.gz): every call,
  inherited task metrics and every scenario, including unfavorable cases.
- [Audit](results/spatial-source-envelopes-audit-20261208/report.json.gz): independent
  geometry, packet extents, inverse work, causal query counts and scenario sums.
- [Summary](results/spatial-source-envelopes-summary-20261208/report.json.gz) and
  [summary source](source/summarize-spatial-source-envelopes-20261208.py): selected
  complete rows for review; the profile retains the complete grid.

Reproduce the public stages from the experiment repository root:

```sh
python scripts/profile_spatial_source_envelopes.py \
    --parent reports/statistics/2026-12-04-spatial-joint-modes/spatial-joint-p1536-200-20261204/report.json.gz \
    --output results/spatial-source-envelopes-replay
python scripts/audit_spatial_source_envelopes.py \
    --profile results/spatial-source-envelopes-replay/report.json \
    --output results/spatial-source-envelopes-audit-replay
```

Use the existing pinned dependencies and appropriate memory/disk limits.
Directories must be new. The parent and all four old NPZ attachments are
already tracked; no weights are required. The summary prototype's original
input/output paths are recorded in its source.

The recorded execution commits remain distinct from later test-only amendments.
Actual sources: profile `e9ac56a4`, audit/summary `d1c7bd71`; source hashes are in
each report. The focused final suite passes 29 tests, including seven damaged
record/grid/aggregate rejections. An initial hand-counted test expectation was
corrected; original failure history is retained, and scientific payloads are
unchanged.

These are maxima of ideal independent work demands. They omit readiness,
contention, fill/drain, weight setup and encoder implementation. Ratios are
neither hardware speedups nor speedup bounds. Hypothetical BF16 source placement
does not inherit a BF16 quality result from the FP32 parent. Prepared packets
exclude their preparation cost. Physical SRAM accesses and total energy are
not inferred from packet byte extents.
