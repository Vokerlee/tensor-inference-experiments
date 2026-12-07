# Consecutive native LTX operands and exact HIGH-state controls

[index.json](index.json) binds 64 complete statistical attachments: two native
capture manifests, the four-control/M-tile screen, its independent audit and
60 compressed per-context records. Existing compressed records retain their
original container bytes, so referenced attachment hashes remain valid.
No activation or weight arrays are copied into this capsule.

Twelve complete native operands cover blocks 0/23/47, steps 0/49 and the
attention/FFN output projections. All 48 old sampled source rows match bit for
bit. The independent audit checks all 31,457,280 activation values through
separate affine9 arithmetic, context coverage, HIGH-distance histograms,
execution counts and aggregate reconstruction. The [interpretation](../../2026-12-07-contiguous-high-state.md)
explains the 5.23% selected-input array-vector reduction and its limits.

## Executed sources and reproduction

Native captures execute clean revision `f4b46a49`; the screen uses `d1b3b72f`,
the independent audit `19f213ea`, and archive support `33dc6e98`. Original
commits remain on `origin/dev`. Use the pinned experiment environment,
existing pinned LTX checkpoint, native prompt archive and the original
`ltx-portable-native-projections-v2-20261202` capture. The old capture supplies
the anchor rows and previous-step latent; these are required inputs, not
silently regenerated approximations.

Run with fresh output directories and explicit host/cgroup/GPU limits:

```sh
.venv/bin/python scripts/capture_ltx_contiguous.py \
    --parent results/ltx-portable-native-projections-v2-20261202 \
    --prompt results/ltx-portable-native-prompt-20261202 \
    --steps 0 49 --blocks 0 --output results/fresh-contiguous-block0
.venv/bin/python scripts/capture_ltx_contiguous.py \
    --parent results/ltx-portable-native-projections-v2-20261202 \
    --prompt results/ltx-portable-native-prompt-20261202 \
    --steps 0 49 --blocks 23 47 --output results/fresh-contiguous-depth
.venv/bin/python scripts/probe_contiguous_high.py \
    --source results/fresh-contiguous-block0 results/fresh-contiguous-depth \
    --output results/fresh-contiguous-screen
.venv/bin/python scripts/audit_contiguous_high.py \
    --source results/fresh-contiguous-screen/report.json \
    --capture results/fresh-contiguous-block0 results/fresh-contiguous-depth \
    --output results/fresh-contiguous-audit
```

## Resources and limits

[Resources](resources.json) and actual [logs](logs/) record successful runs and
158 passing combined tests. Native captures are bounded at 3GiB host memory,
zero swap, two CPUs, half the GPU allocator and a live4GiB Windows-host disk
guard. One transformer block is resident; peak parameter storage is709,124,352
bytes. Cgroup cache reclaim hits the memory cap during shard reads, with no
OOM or kills. GPU allocator peaks are below0.8GiB; CUDA context/system memory
is outside those allocator measurements. The NumPy screen/audit use200MiB,
zero swap, one CPU and a live2.5GiB guard, without cap events. No models are
downloaded or copied. New local full-row source archives total about43MiB.

The original small native clip/prompt is not a representative generation
benchmark. Quantized codes are fixed; no actual receiving weights, physical
registers/ports/queues, target energy or full quantized-generator quality are
measured here. Proposed packet bytes are not a serialized hardware protocol.
Known frequent-symbol compensation and differential reuse remain baselines.
