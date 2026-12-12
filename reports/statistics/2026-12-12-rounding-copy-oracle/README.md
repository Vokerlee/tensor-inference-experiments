# Limited-copy rounding: preserved evidence

Hosted run [48970598798](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48970598798), job150620281946, source `bcec988c3397d9f6e6dabd6822442b9e50810c85`.
Immutable source tag: `research/rounding-copies-source-20261212`.
Six hand-anchor tests and independent exact replay passed for4566 source-row/bit cases,24 operator/bit cases. Input NPZ bytes:11966955.

`evidence.zip` contains the complete losslessly compressed report and independent audit. The source hashes and input parent hashes are preserved. No new models, parameters or receiving products were created. Historical panel scores audit FP64 quantization-error products, not a native accelerator or final neural task.

`attempt-1.log.gz` preserves the failed isolated-test imports. `attempt-2.log.gz` preserves successful numerical steps followed by an export-cap failure. The final export applies lossless compression only after independent replay. Failed controls are not discarded.

`hosted-log.json.gz` plus the capsule reconstruct the entire successful job log, including timestamps and interleaved stderr, without duplicating its base64 payload:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-rounding-copy-oracle/hosted-log.json.gz \
    reports/statistics/2026-12-12-rounding-copy-oracle/evidence.zip hosted.log
```

All recorded counts, source hashes and raw-log identities are in `manifest.json`. Reproduction uses `scripts/probe_rounding_copy_oracle.py` followed by `scripts/audit_rounding_copy_oracle.py`. Source candidate codes are not stored in the old archive; method slots are nominal. The oracle sees reference errors and receives free selection/generation, so it is not an implemented runtime controller.
