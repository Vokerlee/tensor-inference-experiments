# Exact unary sharing and prefix evidence

The 116,128-byte `evidence.zip` preserves the full exact distributions,
all operands and prefix cases, versioned producer sources, an independent
auditor, and original guarded-run logs. SHA-256:

`3b8b09639cbb9c0d62c29d9e249080a5894c52f1b973a354cd00b35008763dc4`

Run with the Python standard library, without models or downloads:

```sh
python3 reports/statistics/2026-12-09-unary-sharing/audit.py
```

The audit verifies every archive member and source hash, then reconstructs
all 126 lane-pair joint tables, 1398 distribution bins in eight cases and 1420
prefix cases. The script does not import the producer's arithmetic routines.
Report and source commit identifiers are recorded in `manifest.json`.

Fresh independent seed words are assumptions of the tested random models.
The capsule is not a PaYN implementation, a neural-network quality test, a
hardware benchmark or an energy measurement. Fixed source encoding and exact
accumulation are part of its declared numerical contract.
