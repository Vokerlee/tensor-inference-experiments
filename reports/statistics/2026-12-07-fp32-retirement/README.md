# Exact correction using the fixed FP32 array-output port

[index.json](index.json) preserves the complete12-call FP32 retirement replay,
independent dense audit and verification summary. [evidence.json](evidence.json)
binds44 executed script snapshots, six test files, the passing38-test log and
both guarded-run resource records. No tensor or model is copied.

Both numerical runs use clean public
`9e4f8a2dfedb0080891a9d8110113b777a06ae0f`. The FP32 path consumes the LOW dot
as FP32, forms sparse HIGH/offset correction in FP32, and scales that FP32
result directly. I32 conversions are offline hash/oracle diagnostics. All
compared call dictionaries exactly match the earlier
[integer-reference receiver](../2026-12-07-header-endpoint-receiver/README.md).

Restore the parent campaigns' pinned data and use new output directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/header-endpoint-cohorts-20261207/report.json \
    --retirement fp32 \
    --compare results/bounded-ltx-header-endpoint-20261207/report.json \
    --output results/fresh-fp32-retirement
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-fp32-retirement/report.json \
    --output results/fresh-fp32-retirement-audit
```

All196,608 new-policy output words and7,864,320 integer words/chains/metrics/work
match independently; all six old policy controls also reproduce. The primitive
explicitly assumes a correct I8 LOW dot encoded as canonical FP32 integers,
RNE binary32 correction and the bounded K256 query domain. It does not assume
that native FP8, analog arithmetic or arbitrary custom target math meets this
contract. Negative-zero LOW inputs and out-of-domain values are rejected.

Both actual runs use200MiB/no swap/one CPU and a live2.5GiB host-headroom guard,
with VmHWM101,244/90,884KiB and zero OOM events. Numerical port compatibility
does not establish packet capacity, physical throughput, area or energy.
Hardlinked evidence is immutable; reruns need fresh directories.
