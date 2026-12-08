# Packed-component receiver: complete execution evidence

[Index and compressed/decoded hashes](index.json) preserve five full payloads.
Weights, input captures and output tensors are excluded.

- [Bounded frozen gate](results/packed-receiver-frozen-20261208/report.json.gz): twelve distinct geometries, first four regions, 36 format checks.
- [Complete current decoder](results/packed-receiver-current24-20261208/report.json.gz): original and packed cases at fixed R16.
- [All current dispatch headers](results/packed-receiver-current24-20261208/source-headers.jsonl.gz): 591 per case, logical grids and physical products separated.
- [Independent header/work audit](results/packed-receiver-current-audit-20261208/report.json.gz).
- [Historical source and resource verification](results/packed-receiver-verification-20261208/report.json.gz): 126 source hashes, old-control equivalence, complete coverage and capped-job records.

All three numerical/audit campaigns ran at clean source `90a51695`. The original
control also matches its preserved historical calls and headers. Same output
words establish this execution contract, not physical SRAM, queue feasibility,
energy or new algorithmic novelty. No new source calibration is introduced.

[Interpretation and reproduction](../../2026-12-08-packed-components-receiver.md).
The newer service profiler reads the compressed campaign directly. Use
`scripts/archive_statistics.py --verify --output` with this capsule directory
to verify its index. For older commands requiring raw JSON, decompress the
indexed payload to its recorded source path; preserve compressed header bytes.
