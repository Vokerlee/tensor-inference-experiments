# Conservative state headers before the new receiving product

[index.json](index.json) preserves three complete statistical payloads: the
actual twelve-call candidate, independent replay and verification summary.
[evidence.json](evidence.json) binds 51 executed script snapshots, thirteen test
files, the 64-test log and resource profiles. No model/tensor copies are added.
Inputs are hardlinked and immutable; reruns must use fresh output directories.

Producer: clean `cc09feef817bae561f1c4af2ca2d97b4216c4cb5`.
Independent audit: clean `e5a1fbca87049d8682a323c183b0b57e5eafd9b7`.

With pinned parents restored, reproduce using:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 --partial-storage --early-partial-storage \
    --compare results/bounded-ltx-partial-storage-20261207/report.json \
    --output results/fresh-early-storage
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-early-storage/report.json \
    --output results/fresh-early-storage-audit
```

All original call dictionaries and four storage controls remain exact. The new
candidate matches all twelve actual-max scaled-FP16 final hashes. Independent
checks cover 196,608 new output words and 14,976 header/prefix records, alongside
all original integer products and stored-state comparators. No new-output max
selects the current exponent; such maxima/error factors in the report are
explicitly offline diagnostics. Four sampled rows do not establish full-model
quality, native M256 service or hardware energy.

Both runs use 200MiB/no swap/one CPU and a live 2.5GiB host-space guard. They
reach the cgroup cap and trigger memory reclaim, with zero OOM; actual profiles
are retained. Producer/audit VmHWM is 214,176/123,984KiB. These host measurements
are not device cycles or hardware cost. Avoid larger runs under current disk
constraints. See the [report](../../2026-12-07-early-partial-header.md) for prior
work, the ordinary-FP16 control and remaining old-state service dependency.
