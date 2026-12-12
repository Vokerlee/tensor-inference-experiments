# Complete empirical precision threshold families

See [the interpretation](../../2026-12-12-empirical-precision-frontier.md).

`evidence.zip` retains `report.json`, `frontiers.npz` and independent
`audit.json`. Every distinct threshold, all unsafe states, per-row actions,
both matched cost/risk comparisons and all 64 parent-policy compatibility
checks are preserved. The immutable parent capsule holds the observations
and numerical labels; raw models and source captures are not duplicated.
`manifest.json` binds all members, tested source and parent capsule.

Run 48932057612 / job 150496464331 passed six tests and independent complete
replay of 2120 threshold states at
`8d754a2e9145018f26e89a92c51e5a2947d4943a`; source tag
`snapshot/empirical-precision-frontier-2026-12-12` retains that source.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-empirical-precision-frontier/hosted-log.json.gz \
    reports/statistics/2026-12-12-empirical-precision-frontier/evidence.zip \
    /tmp/empirical-precision-frontier.log
```

This is a label-using oracle information diagnostic, not deployable threshold
calibration, independent confirmation, numerical certification, final-network
validation or a physical energy measurement.
