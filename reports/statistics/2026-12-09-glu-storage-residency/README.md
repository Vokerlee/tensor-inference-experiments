# GLUMBConv storage, local errors and RAW fusion control

This evidence separates a partial-cache trace, an existing-capture error
diagnostic and a finite-memory geometry control.
None measures hardware energy or whole-network quality.

See the [interpretation and comparison tables](../../2026-12-09-glu-storage-residency.md).

`evidence.zip`: 195,032 bytes, 26 members; SHA-256
`342ca775e41edca870cb12ae42cd28450f2ef58d9d57d086b25899eb08dfea56`.
It preserves reports, audit receipts, executed sources and five resource logs.
`derived/` preserves all 56 code/exponent/error NPZs, 23,155,422 bytes; their
hashes are in `manifest.json`. Original activations, owned weights and models
are not duplicated. Local NPZs are hard links to the measured outputs.

From the experiment repository root:

```sh
python3 reports/statistics/2026-12-09-glu-storage-residency/audit.py
```

This standard-library audit checks all preserved hashes and independently
counts all 40 RAW stripe schedules. It verifies the recorded numerical audit,
not the underlying neural arithmetic a second time. The separate NumPy audit
is `scripts/audit_glu_storage_error.py`; it requires existing owned capture
weights and imports no producer codec/numerical helpers. To rerun it, extract
`data/storage-error.json` from the capsule as `report.json` into a temporary
directory and place the `derived/` files alongside it. Supply that directory
with `--evidence` and existing owned inputs with `--capture`. It does not
download or restore weights. The cache auditor is
`scripts/audit_glu_residency.py`; its source and receipt are also preserved.

Resource limits: 3 GiB maximum, 2560 MiB high watermark, no swap, two CPUs
and at least 4 GiB Windows free space. Paths in receipts are historical
provenance. Model execution and downloads were not required.
