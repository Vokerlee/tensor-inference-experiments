# Complete empirical operator-held-out precision readouts

See [the interpretation](../../2026-12-12-empirical-precision-transfer.md).

`evidence.zip` retains `observations.npz`, `report.json` and independent
`audit.json`. Every source-only/receiver-diagonal score, empirical target,
operator/case/row identity, decision and all 64 policy summaries are retained.
The three immutable parent capsules provide sources, column energies and
reference norms; raw models and those sources are not duplicated here.
`manifest.json` binds all members, tested source and parent capsules.

Run 48930436762 / job 150491109941 passed four tests and independent complete
replay at `8693347424927ec6a9ad9dd0d92fe1d9d97e8e31`; source tag
`snapshot/empirical-precision-transfer-2026-12-12` retains that source.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-empirical-precision-transfer/hosted-log.json.gz \
    reports/statistics/2026-12-12-empirical-precision-transfer/evidence.zip \
    /tmp/empirical-precision-transfer.log
```

The data establish a discovery-corpus information-value comparison, including
unsafe choices. They provide no pointwise or statistical certification,
independent confirmation, final-network accuracy or measured energy benefit.
