# Compatible integer stream — 7 December 2026

Two immutable statistical payloads with original, payload and compressed hashes
in [index.json](index.json). No model, activation or output tensors are included.

- [Complete streamed replay](results/compatible-integer-stream-20261207/report.json.gz): all 48 operators, 270 receiving groups, integer and FP32 identities, typed retained state and conditional result reservations.
- [Resources and tests](results/compatible-integer-stream-resources-portable-20261207/report.json.gz): complete process measurements, final 354-test regression and initial corrected adapter failures. Machine-local/private runner command arguments are omitted; numerical measurements are retained, and the complete local resource report is hash-identified.

See the [arithmetic and state comparison](../../2026-12-07-compatible-integer-stream.md).
From the repository root, verify with:

```sh
python3 scripts/archive_statistics.py --verify --output reports/statistics/2026-12-07-compatible-integer-stream
```
