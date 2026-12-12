# Source-only compact-dual observation

[Run 48956587196](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48956587196),
job 150575919124, source `0099f34133f5a65b242a5b3782e654c5737ae35e`:
three tests and independent exact replay of 3168 row/bit/format cases and
1,437,696 rational corrected output entries. The first attempt passed.

- `evidence.zip`: every row, radius, coefficient, comparison and counter;
  four prepared metadata files; independent `audit.json` and source identities.
- `hosted-log.json.gz`: full successful log in the shared lossless archive
  format, referencing the retained capsule without duplicating its base64.
- `manifest.json`: capsule/member/source/parent hashes and hosted handles.

Restore the log with `scripts/research_log_archive.py`, operation `restore`,
the log archive, capsule and a new destination path. The byte archive preserves
timestamps, the original capsule framing and all resource counters exactly.
The capsule has 498,208 bytes and SHA256
`0194c9c4980b293827784b9b736b9289562156384510b50221c94c6d6aa0e9d7`.

All preceding full-output groups and three prespecified metadata formats are
retained, including rejected zero corrections. The current source residual
and prepared weight-only metadata determine the actual FP32 coefficient;
the observer has no reference-output argument. Reference outputs are used
afterward for independent validation. The receiving product and output
epilogue are exact in this phase; finite hardware and final-network/energy
claims are explicitly excluded. See the
[interpretation and cost boundaries](../../2026-12-12-compact-dual-observer.md).
