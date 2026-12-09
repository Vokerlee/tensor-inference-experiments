# Residue weight-service evidence

The archive retains the complete primitive receipt and all arrays, including
compact/expanded weights, raw/inverse products and every folding stage. It also
keeps all 76 priced admission groups and hypothetical rate conditions, test
logs and bounded-run resource records. Parent captures/checkpoints and the
earlier 11 MB admission capsule are referenced, not copied.

The manifest pins publicly reachable execution and test revisions. The probe
uses only NumPy and the standard library from the existing pinned environment.

```sh
.venv/bin/python -m pytest -q tests/test_residue_weight_service.py tests/test_residue_winograd_range.py
.venv/bin/python reports/statistics/2026-12-09-residue-weight-service/audit.py
.venv/bin/python scripts/probe_residue_weight_service.py --output /tmp/residue-service
```

The audit imports no producer implementation. Canonical integer matrices
independently check the straight-line outputs; modular identities check every
fold stage. It reconstructs the priced populations from the parent admission
masks and checks all counts/rates. It does not prove a realizable hardware
schedule, reproduce the cited circuits or establish energy/performance gains.
