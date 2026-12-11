# Complete saved-headroom evidence

This capsule preserves the actual output of
[run 48779378070](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48779378070),
job 149963476210, attempt 1. Producer, independent scalar auditor and all
12 hand-derived tests passed on source
`8dbd2f383ebd3bc55cc24e87bfb2508abc136112`, retained by immutable tag
`snapshot/saved-headroom-2026-12-11`.

- `evidence.zip`: 262,711 bytes, 27 members; `report.json`, `audit.json`,
  all 20 per-case NPZ files and five executed producer/helper source snapshots.
- `manifest.json`: exact member hashes, input capsule identities, report hash,
  compressed-file hashes and the hash/size of the original uncompressed log.
- `audit.json`: separate small receipt for the actual report and 5,845,248
  independently replayed spectral scalar decisions, alongside moment/control
  mask and aggregate checks.
- `runner.json`: immutable run identity, source hashes and host resource caps.
- `run-log.txt.gz`: complete original job log compressed with deterministic
  gzip; decompression must reproduce its recorded raw hash and byte count.

Capsule SHA-256:
`5aeba6dd49ae0abd212588f9798cb1e34644b1c0d053dfab8543d78d8de60703`.
Original producer-report SHA-256:
`a9747ede8188e444f9a41403e47070c93539cdc41637b9ba5cac3ea6cba6d789`.

The report indexes all masks by explicit width, budget, risk, observer and
rank definitions. No favorable subset replaces the complete grid. Each
per-case file retains boolean row/cohort decisions, both spectral admission
curves for ranks 0–128, raw/used spectra and numerical variance diagnostics.
The report includes valid group lengths and spectrum/zero-reference diagnostics.

The standard hosted runner used a sparse source-only checkout and existing
owning dependency pins. No network models, model downloads, caches or Actions
artifact uploads were involved. The small result was encoded in the job log,
retrieved and verified byte-for-byte; arrays were not imported or numerically
replayed locally. GNU `time` stderr records are interleaved inside the log's
capsule markers; remove only those tab-prefixed time records and timestamp
prefixes before base64 decoding, then verify the exact header hash and size.
The original unmodified log is retained.

For numerical replay on a suitable host, use the immutable source tag and
its owning dependency pins, then run:

```sh
python -m pytest -q -p no:cacheprovider tests/test_saved_headroom_metrics.py
python scripts/probe_saved_headroom.py --output results/saved-headroom-replay
python scripts/audit_saved_headroom.py results/saved-headroom-replay
```

The original two input capsules are tracked in that source. For replay of the
archived output itself, first verify all manifest hashes, extract it to a new
owned directory below `results/`, and pass that directory to the auditor.
The separate auditor, test and workflow sources are retained by the immutable
tag; the five embedded snapshots alone are not a complete dependency closure.

This is a numerical diagnostic on saved statistics, not a reconstruction of
the raw neural products or a certified eigenvalue enclosure. The old raw-input
audit remains separately preserved with the conditional input capsule. True
denominators, means and output biases are offline oracles; the optimistic
credit floor is not a safe variance bound. There is no final-task quality,
whole-network, native-arithmetic, target-latency or energy guarantee.

The [interpretation report](../../2026-12-11-saved-headroom.md) separates the
tested error law, probability-bound family and observer-information limits.
