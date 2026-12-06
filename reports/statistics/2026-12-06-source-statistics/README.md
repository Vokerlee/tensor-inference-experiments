# Source diagnostics with unchanged frozen and propagated arithmetic

[Index](index.json) contains five completed reports:48 frozen operations,
observational128px/256px complete-decoder repeats and two independent quality/
count audits. [Evidence](evidence.json) binds16 command/log/output/summary
attachments. Repeated outputs are hardlinks to verified previous arrays;
no full activations or models are copied.

At clean source `941bb1c6387acefdeed370dbfada8def0fc92643`, use fresh destinations:

```sh
.venv/bin/python scripts/probe_producer_batch_receiver.py --reference results/producer-column-full48-20261206/report.json --output results/producer-batch-source-stats-full48-20261206
.venv/bin/python scripts/probe_cpu_sana_quantization.py --reference results/cpu-sana-reference256-20261206/report.json --batch-proof results/producer-batch-source-stats-full48-20261206/report.json --scope results/supported-winograd-schedules-20261206/report.json --regions-per-batch 16 --previous results/cpu-sana-quantization256-20261206/report.json --output results/cpu-sana-source-stats256-20261206
.venv/bin/python scripts/audit_cpu_sana_quantization.py --source results/cpu-sana-source-stats256-20261206/report.json --output results/cpu-sana-source-stats-audit256-20261206
```

The128px repeat substitutes its128 reference/previous/destination. Restore the
[preceding quality capsule](../2026-12-06-cpu-sana-quantization/README.md) and its
linked inputs first. Summary.py reproduces the diagnostic tables from both new
complete reports with `--source` repeated and an explicit `--output`.

All4320 frozen partial records and4,521,984 final words still match; both full
repeats retain previous output bits, quality and logical work exactly. Source
statistics record one entry per K group and patch batch, checking equality across
repeated N-panel visits rather than duplicating their diagnostic records. That
deduplication does not establish a free transformed-source cache in hardware.

The audits independently recompute saved quality and product multiplicities.
Summary checks diagnostic geometry, histogram coverage and norm relationships;
it does not independently reconstruct activations or source histogram contents.
Input moments, FP64 reconciliation and hash generation are offline observations,
not unpriced deployed controller work. Fifty-three tests passed for this change.
Recorded scopes allow2CPU, no swap,1800M probes/1000M audits; no model downloads.
