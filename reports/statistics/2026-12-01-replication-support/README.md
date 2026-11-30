# Replication preservation and F2 support evidence

One complete clean-source JSON,36full output/code/transform arrays and the log
are preserved with hashes. Source f36e7f8cc7bc9bfb150348fabb6135b2463a0ace.
The inputs are constructed BF16-valued tensors, not pretrained activations.

```sh
.venv/bin/python scripts/report_replication_support.py \
    --archive reports/statistics/2026-12-01-replication-support \
    --output results/replication-support-audited.csv
```

The independent NumPy audit recomputes input replication, floating transforms,
encoded zero-group support, changed values and copy disagreement. Thirty-seven
byte-exact attachments include the log. Archive hashes are checked separately.
Restore through archive_selective_reference_evidence.py --restore.

This is a constructed support counterexample, not a population statistic,
complete-network quality test, or executed hardware gating/energy measurement.
