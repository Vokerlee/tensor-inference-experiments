# Bounded row ordering: disjoint200-input check and comparison

Five complete reports preserve three200-input model trajectories, their independent audit and the matched development/holdout comparison. The prespecification and derived CSV are explicit attachments.

All arrays, modes, per-row omission bounds/routing, progress records, logs and
reservation witnesses are preserved. 20 logical attachments have
15 distinct payloads; local immutable aliases use hardlinks. Prepared W8 containers
are shared by content; no checkpoint or dataset is copied here.

## Inputs and comparison

The200-image set uses20/class at offset50, with the same model/checkpoint,
W8 weights,224px preprocessing and arithmetic as the
[development capsule](../2026-12-04-spatial-order-development/README.md).
Input hashes prove zero overlap with this ordering development set; the images
are not claimed unseen by all earlier research. The globalt4 tolerance and
selected layers were fixed before this check; no per-layer retuning or training.

Model/audit source is clean public
`a096cfb779ad7be6083bf88c6bf27ad1f51b507f`; the comparison driver executed
`679ead122e7594563457740e4e36a675416e5219` (PR935).
Exact and leading-bit controls give168/169 correct versus174 for direct POT6
and173 native. Fixed order gives168. These subset counts do not prove population
noninferiority or inferiority, but they prevent an accuracy-dominance claim.
All unfavorable outputs and paired predictions remain preserved.

The independent artifact audit checks14400 calls and491400 budget/admission
tiles. `spatial-order-comparison-20261204/report.json` and `table.csv` join11
quality/cost rows over100/200 inputs with POT6 paired gains/losses. Concrete
source bytes use every saved mode/geometry, not a packed full-model replay.
The development resource queues are not reinterpreted as holdout chip timing.

## Reproduce

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-order-holdout
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-order-holdout --restore /tmp/spatial-order-holdout-restored
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 20 --sample-offset-per-class 50 --cases native pot6 energy-t4 --product-oracle cpu-int8 --fold-inverse-normalization --drop-order ascending --output results/order-holdout-replay
```

Fixed and leading-bit runs use `native energy-t4`, the same200 inputs and fresh
paths. Audit all three with `scripts/audit_spatial_precision_vision.py`.
The comparison command accepts their six development/holdout `report.json`
paths as `--campaign`, the prior integer100 report as `--pot-reference`, and a
fresh `--output`. Exact commands and input parents are recoverable from report
settings and source revisions. No model or dataset download was performed.

Caps were1800MiB for model runs and1400MiB for the audit, with swap disabled
and two CPUs. Peak model RSS is about1175–1182MiB; source reports retain exact
values. The comparison used500MiB. No GPU, RTL, target cycles or joules.
