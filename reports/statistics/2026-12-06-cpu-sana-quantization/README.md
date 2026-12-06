# Propagated CPU decoder quality and actual digit work

[Index](index.json) contains complete128px/256px comparisons and two independent
saved-array/count audits. [Evidence](evidence.json) binds14 attachments: four
small modified outputs, commands/logs and the reproducible summary script/data.
References remain linked to the preceding capsule; no checkpoint or full-layer
activation is copied. Both resolutions crop the same reused latent condition.

At clean source `84586130c0480409e2cf17a9b9aa08f73866c243`:

```sh
.venv/bin/python scripts/probe_cpu_sana_quantization.py --reference results/cpu-sana-reference256-20261206/report.json --batch-proof results/producer-batch-full48-20261206/report.json --scope results/supported-winograd-schedules-20261206/report.json --regions-per-batch 16 --output results/cpu-sana-quantization256-20261206
```

The128px pilot substitutes the corresponding128 reference/destination. Restore
[CPU references](../2026-12-06-cpu-sana-references/README.md),
[48-operator batch proof](../2026-12-06-producer-batch-receiver/README.md),
[supported scope](../2026-12-06-supported-winograd-schedules/README.md) and their
linked old inputs first. Use fresh destinations.

At clean source `fbb1ea3d33b00f8f97b9b41ad37661bd3282afab`:

```sh
.venv/bin/python scripts/audit_cpu_sana_quantization.py --source results/cpu-sana-quantization256-20261206/report.json --output results/cpu-sana-quantization-audit256-20261206
.venv/bin/python results/cpu-sana-quantization256-20261206/summary.py --source results/cpu-sana-quantization128-20261206/report.json --source results/cpu-sana-quantization256-20261206/report.json --output /tmp/cpu-quality-summary.json
```

Both audits independently reproduce saved quality with NumPy BF16 RNE and check
all737,280 output words/1,966,080 logical coordinate rows across the two reports.
They do not rerun the NN. The producing runner already requires an identical
fresh CPU original replay and binds all reference/proof/checkpoint/scope hashes.
Fifty pipeline tests plus an independent BF16 rounding test pass.

Recorded probes cap memory at1800M, audits1000M, disable swap, allow two CPU cores
and stay offline. Probe peakRSS is1,283,264/1,414,720KiB. Software batches are
numerical workspace, not new target buffers, latency, throughput or energy.
Only six ordinaryC512 convolutions are approximated; all other operations remain
original. These are forced controls on correlated small crops, not a finished
adaptive controller, independent population quality or novel quantization claim.
