# Packed complex products: native gate and common-budget projections

[Hashes](index.json) preserve five complete statistical payloads. Model weights,
source captures and numerical output arrays are excluded.

- [Clean common-budget profile](results/packed-complex-storage-profile-20261208/report.json.gz).
- [Independent inventory and event audit](results/packed-complex-storage-audit-20261208/report.json.gz).
- [Earlier supplementary budget prototype](results/packed-complex-budget-private-20261208/report.json.gz).
- [Supplementary native same-code product gate](results/packed-complex-two-dot-private-20261208/report.json.gz).
- [Counterfactual full current-header replay](results/packed-complex-two-dot-private-20261208/current-headers.json.gz).
- [Verbatim supplementary prototype hashes](prototype-sources.json).

The main profile ran at clean `9e61ebb1`; the independent auditor at clean
`4a23e5c1`. Supplementary prototype executions have explicit original provenance.
The profile reuses all591 source headers and24 layers from the complete fixed-
difference campaign. It projects context/storage changes; no new complete decoder
or physical bank/queue schedule is claimed.

Restore exact JSONs using `restore_statistics.py` with this index before running
older commands that need raw paths. The original source campaign/header capsule
is already retained separately; new network downloads are unnecessary.

[Interpretation](../../2026-12-08-packed-complex-products.md) and
[historical source/resource verification](evidence.json).
