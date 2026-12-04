# Bounded row ordering: development quality, wire and resources

Thirteen complete reports preserve three100-input model trajectories, three native wire roundtrips, three independent wire audits, three receiver-resource sweeps and the combined model/admission audit.

All arrays, modes, per-row omission bounds/routing, progress records, logs and
reservation witnesses are preserved. 34 logical attachments have
28 distinct payloads; local immutable aliases use hardlinks. Prepared W8 containers
are shared by content; no checkpoint or dataset is copied here.

## Inputs, arithmetic and source

All scientific drivers executed clean public source
`a096cfb779ad7be6083bf88c6bf27ad1f51b507f` (PR928–934).
ConvNeXtV2 Tiny,18 MLP output projections, the same100 cached Imagenette inputs
at ten/class and offset30, native224px preprocessing and original1000-class head.
The current0/4/6/8 source budget, W8 preparation, actual K256 INT8/INT32 products,
ordered FP32 rescaling and folded inverse are shared across policies. Only the
row-omission order changes; narrowing keeps the original fixed priority.

Fixed, exact-cost and leading-bit orders each have an entire model report.
Both sorted controls use the known odd-even16 network:63 compare/exchange nodes,
depth10, stable4-bit row tags; exact64-bit versus coarse7-bit keys. These are
work/key-routing inventories, not synthesized area or target timing/energy.
All57 relevant tests pass, including65536binary inputs and corrupt trace checks.
Fresh fixed outputs/modes match the prior integer trajectory byte for byte.

## Reproduce

Restore the original capture and parent integer data from the
[spatial quality](../2026-12-04-spatial-precision/README.md),
[packet](../2026-12-04-spatial-source-packets/README.md) and
[integer](../2026-12-04-spatial-integer-resources/README.md) capsules.
Use fresh output directories for every command below.

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-order-development
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-order-development --restore /tmp/spatial-order-development-restored
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --cases native energy-t4 --product-oracle cpu-int8 --fold-inverse-normalization --drop-order ascending --output results/order-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_source_packets.py --capture results/spatial-native224-20261204/report.json --campaign results/order-replay/report.json --drop-order ascending --output results/order-packets-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_source_packets.py --evidence results/order-packets-replay/report.json --output results/order-wire-audit-replay
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_receiver_resources.py --campaign results/order-replay/report.json --packet-evidence results/order-packets-replay/report.json --normalization-folded --output results/order-resources-replay
```

Repeat with `--drop-order fixed` or `leading-bit` into distinct output paths.
The independent model auditor takes all three campaign directories in one
`--campaign` argument list and writes a fresh `--output` directory.

## Evidence boundaries

5400 model calls and245700 source-budget/admission tiles are artifact-audited;
wire audits check1800 mode/geometry records and602112 native source coefficients
per policy. Each resource sweep checks432 schedules on input0; all100 inputs
supply work inventories. Local numerical explicit/folded witnesses use the
corresponding native packet masks, not hidden full-model packed execution.
Source/decode/controller queues, register ports, banking and physical energy
remain unpriced. Sorted controller work is once per prepared source, not per N
panel. The observer still computes all three integer-square streams.

Model jobs used1800MiB caps, resource jobs1400MiB, swap disabled and two CPUs.
Peak model process RSS is recorded in each report; transient service memory
counters are not reliable process RSS. CPU elapsed time is not target time.
