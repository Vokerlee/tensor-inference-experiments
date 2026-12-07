# Executed exact byte windows — 8 December 2026

Seven complete statistical payloads retain original, decoded and compressed
hashes in [index.json](index.json). No models or numerical tensor/image archives
are included.

- [SANA frozen receivers](results/byte-window-sana-receivers-20261208/report.json.gz): all56 saved calls, all1152 output columns, two source/offset modes and eight family/threshold controls.
- [LTX frozen receivers](results/byte-window-ltx-receivers-20261208/report.json.gz): twelve selected full256-row/fullK/firstN128 inputs, with the same controls.
- [Full SANA header-window trajectories](results/byte-window-sana-trajectory-20261208/report.json.gz): all1024 source rows, both complete two-step variants and historical native/sample/repeat gates.
- [Full stronger binary control](results/byte-window-sana-binary16-trajectory-20261208/report.json.gz): ordinary A9 with sparse threshold16, retaining the original trajectory.
- [Trajectory audit](results/byte-window-trajectory-audit-20261208/report.json.gz): every historical source/grid/output identity and structural work invariants; matched ordinary differences against the stronger control.
- [Negative audit checks](results/byte-window-negative-audit-20261208/report.json.gz): four altered output/counter/floating-offset/policy-product records are rejected.
- [Resources](results/byte-window-resources-20261208/report.json.gz): eighteen terminal stages,406 passing regression tests, the corrected analytic test expectation and zero OOM events.

Frozen action counts match the separately implemented
[histogram/count capsule](../2026-12-08-affine9-byte-window-counts/README.md).
The full-trajectory JSON audit checks recorded identities and structural work;
it does not independently reconstruct every full-row routing decision. These
are functional CPU/CUDA executions, not target-chip energy/timing measurements.

Verify from the repository root:

```sh
python3 scripts/archive_statistics.py --verify --output reports/statistics/2026-12-08-affine9-byte-window-execution
```

Numerical sources through the executed trajectory controls are retained by
`snapshot/affine9-byte-window-2026-12-08`; the audit additionally records its
clean experiment commit and source-file hashes.
