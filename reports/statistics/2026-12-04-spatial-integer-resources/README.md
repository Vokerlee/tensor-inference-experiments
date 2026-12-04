# Spatial inverse resources and full-network integer evidence

Eight complete reports preserve explicit/folded inverse resource sweeps, two
matched100-input integer model trajectories, independent artifact and paired
trajectory audits, an arithmetic-divergence comparison, and a queue replay on
the actual integer model modes. All arrays, two schedule witnesses per resource
campaign, progress records and execution logs are retained. The24 logical
attachments contain19 distinct byte payloads (21,326,124B); immutable local
raw/capsule aliases share inodes. No checkpoint or dataset is copied here.

## Executed clean public sources

| Campaign | Source commit | Scope |
|---|---|---|
| `spatial-inverse-resources-20261204` | `e5310ad071bd7f787c29ec84b1f429f95ee87877` | Explicit inverse; all100 old modes, input0 queues, local QDQ witness |
| `spatial-inverse-folded-resources-20261204` | `96cdb1eee87693ec873b40ce7d52f874b06fb233` | Folded inverse; same old modes/queues, paired local integer witness |
| `spatial-integer100-20261204` | `96cdb1eee87693ec873b40ce7d52f874b06fb233` |100 inputs; native/POT8/POT6/energy-t4, explicit integer inverse |
| `spatial-integer-folded100-20261204` | `96cdb1eee87693ec873b40ce7d52f874b06fb233` | Same100 inputs; native/energy-t4, folded inverse |
| `spatial-integer-artifact-audit-20261204` | `7f273db1d98e1be90435267db7a5b0199a9b0a4d` | Weights, metrics,7200 calls,163800 budget records and integer inventories |
| `spatial-integer-pair-audit-20261204` | `7f273db1d98e1be90435267db7a5b0199a9b0a4d` | Byte identity of7204 saved arrays and matched calls |
| `spatial-arithmetic-divergence-20261204` | `3531aa969619a3c7fb6059edab84887bd6eff99b` | Local fixed-input difference versus network mode/logit divergence |
| `spatial-integer-folded-resources-20261204` | `3531aa969619a3c7fb6059edab84887bd6eff99b` | All100 integer modes; input0 queues; local integer witness |

Parent data are in the existing
[spatial quality capsule](../2026-12-04-spatial-precision/README.md) and
[wire capsule](../2026-12-04-spatial-source-packets/README.md). Their reports and
container hashes are explicit dependencies, rather than duplicated payloads.
Model reports record the pinned ConvNeXtV2 Tiny checkpoint, all100 image hashes
and native224px preprocessing, environment and source hashes. No new download,
calibration, thresholds selected from outcomes, GPU or chip simulator was used.

## Verify and reproduce

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-integer-resources
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-integer-resources --restore /tmp/spatial-integer-restored
```

Restore parent evidence first and place the restored `results/` under the
experiment checkout without replacing existing evidence. All experiment output
directories must be fresh. For the model pair:

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --cases native pot8 pot6 energy-t4 --product-oracle cpu-int8 --output results/integer-replay
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --cases native energy-t4 --product-oracle cpu-int8 --fold-inverse-normalization --output results/integer-folded-replay
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_precision_vision.py --campaign results/integer-replay results/integer-folded-replay --output results/integer-audit-replay
.venv/bin/python scripts/audit_spatial_integer_pair.py --explicit results/integer-replay --folded results/integer-folded-replay --output results/integer-pair-audit-replay
```

For matched integer-mode resource accounting:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/profile_spatial_receiver_resources.py --campaign results/integer-replay/report.json --packet-evidence results/spatial-source-packets-20261204/report.json --normalization-folded --output results/integer-resources-replay
```

The original source revisions distinguish implementation/provenance; use those
commits for exact-source reproduction. Current source retains the defaults.
Executed jobs had cgroup memory limits of at most1800MiB, swap disabled and two
CPU cores each. Actual model peak RSS was about1045/1052MiB. Do not use the
transient service's tiny terminal memory counter instead of process RSS.

## Evidence boundaries

Model quality, all100-input operation inventories, input0 constructive queues,
and one-source numerical witnesses are separate evidence. Exact paired array
identity is observed in the checked numerical domain; it is not a universal
floating-point theorem or a cheap hardware guard. Queue service ticks assume
resources and exclude source/decode/bank/PPA costs; they are neither measured
nor predicted chip cycles. No target joules or end-to-end hardware speedup.
