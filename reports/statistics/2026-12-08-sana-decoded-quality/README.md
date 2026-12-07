# SANA decoded-image comparison — 8 December 2026

Two immutable statistical payloads, with original/payload/compressed hashes in
[index.json](index.json). No model, latent, image or error arrays are included.

- [Complete comparison](results/sana-decoded-quality-20261207/report.json.gz): historical/repeat trajectory gates, all projection identities, native decoder loading and full-resolution raw/pixel metrics for the three fixed controls.
- [Resources](results/sana-decoded-resources-20261208/report.json.gz): seven focused tests, complete run, memory limits/reclaim and live host-space guard measurements.

See the [comparison and scope](../../2026-12-08-sana-decoded-quality.md).
From the repository root, verify with:

```sh
python3 scripts/archive_statistics.py --verify --output reports/statistics/2026-12-08-sana-decoded-quality
```
