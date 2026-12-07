# Matched early/late row inverse traffic evidence

[index.json](index.json) retains five complete reports: early/late smoke,
early/late twelve-operator probes and the symbolic event audit.
[evidence.json](evidence.json) binds twenty source/log/verification attachments.
No checkpoint, new neural output or intermediate tensor copies are archived.

Both full probes executed public source
`3b3f6026abfb9da1553b10529767ecbd103d5de4` under200MiB/no swap/one CPU each.
Peak RSS is92,464KiB early and91,988KiB late. All codes/headers and each
schedule's prior output/work/metric identities match. The source probe retains
independent FP64 checks of integer products. Thirty-seven focused tests pass.

The saved audit verifies twelve historical source blobs per probe and every
panel's per-plane load/store counts and ordered trace hash. It reconstructs
symbolic events without importing the receiver. Deliberately corrupted trace
and count records are rejected. This is separate from numerical execution.

With original frozen inputs and the pinned checkpoint restored, run once for
each `MODE` (`early` and `late`) with a fresh output directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_streaming_f2_receiver.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --im2col-reserve-bytes 524288 --row-mode MODE \
    --output results/fresh-row-MODE
```

Then use `scripts/audit_row_inverse_traffic.py --early .../report.json
--late .../report.json --output results/fresh-row-audit`.
The512KiB extra reservation is a scenario, not an asserted hardware im2col size.
See the [interpretation](../../2026-12-07-row-streamed-inverse-traffic.md) for
logical event reductions and remaining system/physical limitations.
