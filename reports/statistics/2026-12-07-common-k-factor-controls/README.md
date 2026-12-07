# Common-K quantization and scale-placement factor controls

[index.json](index.json) retains four complete reports: one-operator smoke,
corrected six-control/twelve-operator probe, final eight-control probe and
saved-statistics audit. [evidence.json](evidence.json) binds sixteen attachments,
including the failed first-run report and terminal receipt, logs, historical
weight-range statistics, portable audit and executed source snapshots.

Final executed source: `7c781b7b0095eadc12d3b4e33958204b6ad06056`.
All twelve original affine8 output hashes match the independent older receiver
proof, covering1,572,864 output words. The new probe also executes independent
FP64 checks of100,663,296 bounded integer partial-product values across eight
controls. Twelve focused tests pass. Peak probe RSS is98,020KiB in a200MiB,
no-swap, one-CPU scope; no Torch, full model, download or stored output tensors.

The audit checks recorded source hashes against six historical Git blobs and
the original proof identities. It summarizes preserved region-error statistics;
it does not independently re-execute neural outputs. Original frozen patches
and the pinned cached checkpoint remain necessary to regenerate the outputs.
No checkpoint or tensor copies are included here.

The first twelve-case attempt stopped after one operator because a convolution
has no bias. Its untouched report still says running; the attached terminal
receipt records the failure. Fresh corrected runs completed all twelve cases.
The earlier smoke is a deliberately limited run, not full coverage.

Reproduce from the experiment repository with the original inputs restored:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_common_k_precision.py \
    --source results/winograd-post-precision-v2-20261205/report.json \
    --matched results/post-controls-batch-matched48-20261207/report.json \
    --scope results/cpu-sana-ordinary12-256-20261207/report.json \
    --output results/fresh-common-k-factor-controls
```

The portable audit takes `--repository`, `--source` and a fresh `--output`.
Run the probe with an external memory/no-swap limit; full-network experiments
still require enough host disk space. These are frozen-operator controls, not
whole-network quality, physical SRAM feasibility, NPU latency or energy results.
See the [interpretation](../../2026-12-07-common-k-factor-controls.md).
