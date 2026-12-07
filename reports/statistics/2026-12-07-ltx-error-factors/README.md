# Fixed-W8 versus remaining LTX error

[index.json](index.json) preserves three complete statistical reports: twelve
six-policy factor decompositions, their independent dense-reference audit, and
the verification summary. [evidence.json](evidence.json) binds seven executed
script snapshots, two test files, the passing seven-test log, both resource
logs/states and the profiling/guard wrappers. No activation, weight, gate or
output tensor is copied into this capsule.

The factor producer ran from clean public `ff2263bd9b2dad7e94894f26a50bd2c1ae7c383f`;
the independent audit ran from clean public
`e8e5c13d02041f62d61446db72153d894d007f7c`. Both replay all six policy outputs,
product chains and work counters against the previous dense integer oracle.
The parent campaign is bound by hash and preserved in
[the earlier capsule](../2026-12-07-bounded-ltx-refinement/README.md).

Restore the parent campaign's pinned weights and hashed captures, then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_ltx_error_factors.py \
    --source results/bounded-ltx-affine9-full12-20261207/report.json \
    --output results/fresh-ltx-error-factors
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_ltx_error_factors.py \
    --source results/fresh-ltx-error-factors/report.json \
    --output results/fresh-ltx-error-factor-audit
```

Each actual run uses a 200MiB memory cap, no swap, one CPU and a live 2.5GiB
Windows-headroom guard. VmHWM is 92,372/108,068KiB, cgroup memory.max/peak is
209,715,200 bytes including page cache, and both runs have zero OOM events.
Minimum host headroom is 3,185,029,120/3,184,918,528 bytes. These limits are
resource safeguards, not target hardware results.

Dense full-K and grouped FP64 references differ in summation order: none of
their twelve hashes match exactly, while every compared error statistic agrees
within a maximum absolute difference of 1.80e-12. Preserve that distinction.
Four sampled rows per call and fixed captured gates do not establish changed
network quality or a hardware energy saving. Hardlinked evidence is immutable;
reruns require new destinations.
