# Exact threshold and causal search replay

One complete report preserves clean public-source replay08e808ffe1a7ded4f2d02cf5ba4075d25a2f7f95.
Three logical attachments retain every hint/query count, source threshold,
cold evaluation count, source-call offset, exhaustive query table, log and
comparison with the earlier private pilot. Containers use immutable local
hardlinks; this capsule does not duplicate the parent source-error tensors.

The [parent capsule](../2026-12-04-spatial-joint-modes/README.md) contains all four
100/200-input trajectories and their independent artifact audit. Replay checks
43200 calls and1965600 packets, independently rederives their certificates and
recomputes62899200 actual row argmins at the two saved price brackets using
shared integer thresholds. Saved error planes are not independently rebuilt
from hidden activations. No model inference, training or download occurs.

Causal last-price, median3 and Q4 EMAhalf predictors reset per input/layer call.
The current true threshold is read only after predicting the seed. First packets
retain cold search. An exhaustive49x49 seed/threshold search validates a work
lookup; intermediate predicates are answered by the checked monotone threshold,
not by evaluating each intermediate score bank. This is exact search-work
replay, not an actual deployed controller or new task-quality measurement.

The same first-feasible threshold and adjacent bracket imply the same boundary
mixing, selected modes and resulting network outputs. This does not claim a
quality improvement. Worst-case query count rises from8 to9, and some packets
need more work than the cold baseline. Both algebra and predictors are known.

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-joint-thresholds
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-joint-thresholds --restore /tmp/joint-thresholds-restored
.venv/bin/python scripts/replay_spatial_joint_thresholds.py --campaign results/spatial-joint-p0-100-20261204 results/spatial-joint-p0-200-20261204 results/spatial-joint-p1536-100-20261204 results/spatial-joint-p1536-200-20261204 --audit results/spatial-joint-model-audit-20261204/report.json --output results/joint-thresholds-replay
```

Restore parent evidence to its recorded `results/...` paths first, use clean
committed source and a fresh output directory.29 affected primitive/audit/causal
unit cases pass. The bounded CPU replay used1500/1200MiB limits, zero swap and
two CPUs; actual process RSS peaked at243860KiB. No GPU or new cached inputs.

Counts do not measure accelerator time/energy. Shared threshold generation,
subtraction/comparison width, fanout, pipeline state and physical ports remain
unimplemented. Source observation, transforms and inverse work are unchanged.
