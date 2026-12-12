# Complete constructed consumer-group refinement evidence

See [the interpretation](../../2026-12-12-consumer-group-refinement.md).

`evidence.zip` retains the full `report.json` and independent `audit.json`:
988 constructed cases, all 9952 masks and 5929 threshold decisions, including
all controls and the explicitly constructed narrow-boundary witness.
These are not neural captures, final-quality results or physical energy data.
`manifest.json` binds every member and the tested source revision.

Run 48933781511 / job 150502122509 passed four tests and independent complete
literal-matrix replay at `4edba7cc39687c8b56f76dcd75fbc957a78639f6`.
Source tag: `snapshot/consumer-group-refinement-2026-12-12`.

Restore the byte-exact hosted log:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-consumer-group-refinement/hosted-log.json.gz \
    reports/statistics/2026-12-12-consumer-group-refinement/evidence.zip \
    /tmp/consumer-group-refinement.log
```
