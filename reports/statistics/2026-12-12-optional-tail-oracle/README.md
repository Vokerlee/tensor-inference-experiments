# Archived optional-tail oracle evidence

* `evidence.zip`: complete `report.json`, independent `audit.json` and all
  `readouts.csv` rows; original input arrays are referenced without duplication.
* `manifest.json`: exact member identities, tested source, hosted run and job.
* `hosted-log.json.gz`: lossless execution log with capsule payload references.

Restore the original literal hosted log, including timestamps and stderr:

```sh
python scripts/research_log_archive.py restore \
  reports/statistics/2026-12-12-optional-tail-oracle/hosted-log.json.gz \
  reports/statistics/2026-12-12-optional-tail-oracle/evidence.zip \
  /tmp/optional-tail-hosted.log
```

The log archive validates both capsule and reconstructed-log SHA-256. The
destination must not already exist. The capsule SHA-256 is
`6c82aa39165e86a86980406568e3749b92698262174fd540b6b538fe097bf879`.

All 36 old input identities, five fixed bases, four budgets, two granularities
and two hypothetical cost mappings are retained. The ideal omission decision
uses unavailable reference errors. Exact SSE concerns stored FP64 errors only;
main/tail issue proxies are not hardware time, energy or final-network results.
See the [interpretation](../../2026-12-12-optional-tail-oracle.md).
