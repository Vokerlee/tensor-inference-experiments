# Realized residual joint projection: complete finite evidence

See [the interpretation](../../2026-12-12-realized-residual-projection.md).

- `evidence.zip`: all 17,184 exact records in `cases.jsonl.gz`, the full
  `report.json` and independent `audit.json`.
- `manifest.json`: exact capsule, member and tested source identities.
- `hosted-log.json.gz`: literal log content plus references into the capsule's
  base64 encoding, avoiding a second copy of the complete result payload.

Restore the byte-exact hosted log with:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-realized-residual-projection/hosted-log.json.gz \
    reports/statistics/2026-12-12-realized-residual-projection/evidence.zip \
    /tmp/realized-residual-projection.log
```

Run 48915656106 / job 150441853220 passed five tests and complete independent
replay at `db0dee6148aea049495bf8eb20b68de7ec0b4df0`; immutable tag
`snapshot/realized-residual-projection-2026-12-12` retains that source.
The parent deterministic records stay in their unchanged parent capsule.
No new models, weights or local numerical execution were used. This evidence
establishes exact finite premises, not native arithmetic, neural prevalence,
whole-network quality or hardware energy.
