# Finite generic admission evidence

`evidence.zip` contains eight complete case NPZ files, report.json and
audit.json. It preserves actual HIGH/LOW output words, all observer/kernel
radii, decisions, scalar work, served flags and six preparation/program
scenarios. The audit includes exact integer-lattice discrepancy records.
`manifest.json` binds every member and parent capsule; `runner.json` binds
the tested source, package ownership and hosted resource limits.

The arithmetic is a declared IEEE model, not verified custom-device behavior.
INT8 K256 is proposed. Native iid RNG, final-network quality, energy and a
complete port/vector schedule are not established. Four small parameter
intervals were downloaded only on the hosted runner; no model was executed.

Restore the exact final log using the recorded byte-only helper:

```sh
python scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-native-generic-gate/run-log.json.gz \
    reports/statistics/2026-12-12-native-generic-gate/evidence.zip \
    /tmp/native-generic-gate.log
```

`initial-control.log.gz` and `provenance-control.log.gz` retain the complete
earlier successful logs, including their complete embedded capsules. Their
JSON receipts bind raw log hashes and source IDs. All eight complete case
archives are byte-identical across the three runs, as recorded in
`initial-member-comparison.json`. Only provenance and exact-error reporting
were strengthened; no admission parameter was tuned between runs.
