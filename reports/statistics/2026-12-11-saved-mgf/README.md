# Complete finite-law exponential screen

Actual [run 48784446313](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48784446313),
job 149981047422, attempt 1 completed successfully. Immutable source:
`09ecd185d3419f340a7a88011b8108923d09f7ec`, retained by
`snapshot/saved-mgf-2026-12-11`.

The producer covers every original case, width, budget and risk: 20 selected
matrices, 1,888 rows, A4/A6/A8, four relative budgets and three risks. All
12 hand-derived tests passed. A separate supporting-line/scalar auditor
reproduced 1,223,424 row decisions and 12,960 cohort decisions, baseline
controls and family aggregates without importing the producer or MGF metrics.

- `evidence.zip`: 394,940 bytes, 28 members. Contains `report.json`, `audit.json`,
  every case's NPZ arrays and six executed producer/helper source snapshots.
- `manifest.json`: exact member hashes, original input capsule hashes,
  previous comparator-report hash, output report hash and raw log identity.
- `audit.json`: compact independent actual-report receipt.
- `runner.json`: immutable run/source identities and bounded host resources.
- `run-log.txt.gz`: the complete original job log in deterministic gzip;
  decompressed bytes must match the manifest's raw hash and byte count.

Capsule SHA-256:
`064091dbd2d48caeb98d0486506d578b96354a6abfccb6f97be2546b9e4662aa`.
Producer report SHA-256:
`32782a9d25a51b3b59cf70ec1370ef248258ff76e1dc9fda653952564cbc2b54`.

The report indexes all masks and profile arrays and retains the complete
129-point source-law table and hull. Previous moment/rank aggregates are
included by their original report identity. The auditor checks that those
comparators and the actual RNE/MSE controls have not changed.

On a suitable host with the immutable source and owning dependency pins:

```sh
python -m pytest -q -p no:cacheprovider tests/test_bernoulli_mgf.py
python scripts/probe_saved_mgf.py --output results/saved-mgf-replay
python scripts/audit_saved_mgf.py results/saved-mgf-replay
```

For archived-output audit, verify manifest hashes before extracting to a new
owned directory below `results/`, then pass it to the auditor. Input capsules,
auditor dependencies, tests and workflow are retained by the source tag.
The six embedded snapshots alone are not a complete dependency closure.
Manual hosted replay uses `.github/workflows/saved-headroom.yml` with the
complete source SHA and `diagnostic=mgf`.

The bounded standard hosted job downloaded no models and uploaded no cache
or Actions artifacts. Its small result was encoded in the job log and
retrieved byte-for-byte; arrays were not imported or numerically replayed
locally. Timestamp prefixes and interleaved tab-prefixed GNU `time` stderr
records are excluded only for base64 decoding inside the capsule markers;
the exact header size/hash is then checked. The unmodified original log is
retained separately.

This verifies numerical expressions on saved statistics, not the joint RNG
law, finite outward coefficients, actual neural products, whole-network quality
or target-chip timing/energy. Exponential concentration requires a conditional
joint MGF contract stronger than four-wise independence. True relative
denominators remain offline oracles. See the
[interpretation report](../../2026-12-11-saved-mgf.md) for positive and negative
results and the unresolved runtime contract/cost boundary.
