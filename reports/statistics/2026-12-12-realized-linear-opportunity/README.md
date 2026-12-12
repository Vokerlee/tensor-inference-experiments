# Complete real-input linear action-ceiling evidence

See [the interpretation](../../2026-12-12-realized-linear-opportunity.md).
The immutable input and native-baseline parents remain in their original folders.
No model parameters are stored here.

`evidence.zip` retains the eight complete exact-interval NPZ records,
`report.json` and independent `audit.json`. `manifest.json` binds all members,
parents, source revisions and three attempts. The final run is 48917397109 /
job 150447722882 at `10aa1ee56bc2ae22e5e455a8c972b532ccc42505`.

Restore the final byte-exact log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-realized-linear-opportunity/hosted-log.json.gz \
    reports/statistics/2026-12-12-realized-linear-opportunity/evidence.zip \
    /tmp/realized-linear-final.log
```

The import-failure log is `initial-import-failure.log.gz`. That attempt ran no
producer and downloaded no weight intervals. The second attempt completed the
producer but failed at the auditor's command-line interface. Its eight NPZ files
are byte-identical to the final run. To retain its complete capsule and log
without another copy of those arrays, a 3,880-byte recipe reuses their exact
compressed ZIP records. No recompression or array-library import is involved:

```sh
python3 reports/statistics/2026-12-12-realized-linear-opportunity/restore_producer_capsule.py \
    /tmp/realized-linear-producer-only.zip
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-realized-linear-opportunity/producer-only-hosted-log.json.gz \
    /tmp/realized-linear-producer-only.zip /tmp/realized-linear-producer-only.log
```

Both restorations were checked byte-for-byte before temporary copies were
removed. Snapshot tags `snapshot/realized-linear-opportunity-2026-12-12`,
`snapshot/realized-linear-import-control-2026-12-12` and
`snapshot/realized-linear-cli-control-2026-12-12` retain the corresponding sources.
These are information-ceiling results on saved inputs, not task or energy tests.
