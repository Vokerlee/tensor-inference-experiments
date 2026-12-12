# Complete optional-RNE opportunity envelopes

See [the interpretation](../../2026-12-12-pairing-hybrid-envelope.md).

`evidence.zip` retains eight NPZ files, `report.json` and independent `audit.json`.
Every row's exact RNE lower endpoint, hybrid floor and absolute/relative gain
ceiling is retained. The immutable parent capsule contains the reused pair
floors, upper endpoints and reference identities; they are not duplicated here.
`manifest.json` binds all ten members and the parent capsule.

Run 48923100334 / job 150466841723 passed five tests and complete independent
replay at `9a5c36ae6f7bbba41e5224fdc53c554df3baeb5c`; source tag
`snapshot/pairing-hybrid-envelope-2026-12-12` retains that source.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-pairing-hybrid-envelope/hosted-log.json.gz \
    reports/statistics/2026-12-12-pairing-hybrid-envelope/evidence.zip \
    /tmp/pairing-hybrid-envelope.log
```

These are free-selector opportunity ceilings for the saved fixed-W8 linear
outputs, not achieved improvements, final-task accuracy, hardware energy or
a new rounding algorithm. The source branch fetched no model parameters.
