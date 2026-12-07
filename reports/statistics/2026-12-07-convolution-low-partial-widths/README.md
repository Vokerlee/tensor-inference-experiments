# Frozen convolution LOW-product width inventory

[index.json](index.json) preserves three reports: the one-operator smoke,
twelve-operator/eight-control inventory and saved-statistics audit.
[evidence.json](evidence.json) binds thirteen source/log/audit attachments.
No checkpoint, new neural output or intermediate tensor copies are archived.

Executed source: `d54e41eb043ac427b9c5d3e16d11c650bda66ecb`.
The probe observes98,304 physical N128 LOW-product frames per control, before
HIGH corrections, affine offsets, source/W scales and inverse/K retirement.
Some controls reuse identical LOW products; eight controls are not eight
independent datasets. All twelve captured cases reuse the earlier frozen inputs.

Every case matches its prior receiver output hashes, work and metrics. The
saved-statistics audit rechecks12,582,912 output-word identities and seven
historical source Git blobs; it does not re-execute those outputs. The actual
probe retains its independent FP64 integer-product checks. Nineteen focused
tests pass. Peak probe RSS is97,868KiB in a200MiB/no-swap/one-CPU scope.

With original saved inputs and the pinned checkpoint restored:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_common_k_precision.py \
    --source results/winograd-post-precision-v2-20261205/report.json \
    --matched results/post-controls-batch-matched48-20261207/report.json \
    --scope results/cpu-sana-ordinary12-256-20261207/report.json \
    --inventory \
    --compare-receiver results/common-k-full12-v3-20261207/report.json \
    --output results/fresh-low-partial-inventory
```

The attached portable audit accepts `--repository`, `--source` and a fresh
`--output`; keep its `analyze_common_k_factors.py` dependency alongside it.
See the [interpretation](../../2026-12-07-convolution-low-partial-widths.md) for
the failed INT16/INT24 layout, fixed24 comparison and unchanged FP32 port.
