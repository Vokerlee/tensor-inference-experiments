# Exact byte-window count evidence — 8 December 2026

Four complete statistical payloads retain original, decoded and compressed
hashes in [index.json](index.json). No model, source-activation, output or image
arrays are included. The 124,545,494-byte exploratory JSON is retained losslessly
in compressed form; the complete capsule occupies approximately3MiB.

- [Original screen](results/affine9-byte-window-screen-20261208/report.json.gz): both original source grids, all68 calls/3264 contexts, historical hashes, fixed-middle actions and fifteen-extreme oracle bounds.
- [Initial independent audit](results/affine9-byte-window-audit-20261208/report.json.gz): the complete useful-interval histogram oracle and extended threshold controls. Its additional-counter width is superseded below; numerical/action counts are unchanged.
- [Corrected independent audit](results/affine9-byte-window-audit-v2-20261208/report.json.gz): threshold-dependent saturating counters include the overflow state. All13056 original control records and both historical grids still match.
- [Conditional work frontiers](results/byte-window-work-frontier-20261208/report.json.gz): exact rational intervals against every fixed binary threshold0/1/2/4/8/16/32/64; observer/metadata overhead margins and center sensitivity remain explicit.

The full histogram oracle is offline validation. Available candidate windows
use only binary endpoints, a fixed middle window and the current zero point.
Fewer array vectors do not establish energy savings: weight-row reads, signs,
counter/selector metadata and retained source data remain paid resources.

Verify from the repository root:

```sh
python3 scripts/archive_statistics.py --verify --output reports/statistics/2026-12-08-affine9-byte-window-counts
```

Historical executed sources are reachable through
`snapshot/affine9-byte-window-2026-12-08`. For an audit replay, decompress the
original screen only temporarily to the requested `--screen` path; check its
decoded SHA256 against the manifest and remove that expendable raw copy after
use. All observations remain in the compressed capsule.
