# Header identity and actual signed-endpoint LTX receiving

[index.json](index.json) preserves four complete reports: the full336-entry
header identity gate, twelve-call receiving comparison, independent receiving
audit and verification/pooling summary. [evidence.json](evidence.json) binds43
executed script snapshots, five test files, the passing31-test log and all three
guard/profile records. No model, source, weight, gate or output tensor is copied.

Clean numerical source revisions are `2cb0583f6f0a0551fb41614b1f34a3b08a8155f9`
(header gate), `f7758943ce6095912bb3a68effaf555533c001bb` (receiver) and
`b7ff6b9de8a2a0954f5b791f6ebdb62005fd3188` (independent audit).
The [previous endpoint capsule](../2026-12-07-endpoint-refinement/README.md)
and [six-policy parent](../2026-12-07-bounded-ltx-refinement/README.md) retain
the hashed input/weight provenance used here.

Restore the parent campaigns' pinned data and use new output directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_header_endpoint_refinement.py \
    --source results/endpoint-refinement-cohorts-20261207/report.json \
    --output results/fresh-header-endpoint
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_bounded_ltx_endpoint.py \
    --parent results/bounded-ltx-affine9-full12-20261207/report.json \
    --sources results/fresh-header-endpoint/report.json \
    --output results/fresh-ltx-endpoint
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/audit_bounded_ltx_endpoint.py \
    --source results/fresh-ltx-endpoint/report.json \
    --output results/fresh-ltx-endpoint-audit
```

All336 header selections, representation identities, per-row errors and
nonservice statistics match the reduced-endpoint study. All six old receiver
outputs/chains/work reproduce. The independently reconstructed new policy
matches196,608 final words and7,864,320 integer words, all partial hash chains,
BF16/native/gate metrics and correction counts. Its audit imports no endpoint
producer, sparse receiver or producer metrics.

Every run uses200MiB/no swap/one CPU and a live2.5GiB Windows-headroom guard.
VmHWM is88,500/100,800/90,728KiB; cgroup memory.max/peak is209,715,200 bytes
including page cache, with zero OOM events. Resource logs are preserved.
The header's zero extra carrier reads describe a proposed data dependency and
schedule, not measured NumPy or physical chip traffic. Local four-row quality,
fewer array HIGH passes and unmatched local errors do not establish equal-task
energy savings. Hardware ports, partial sums, packet capacity and complete
neural quality remain open. Hardlinked evidence is immutable.
