# Current affine F2 source lifetime evidence

[index.json](index.json) preserves four complete twelve-operator campaigns,
three independent symbolic audits (including the earlier full-cache pair),
and one verification summary. [evidence.json](evidence.json) binds twenty-one
source, test, log and negative-control attachments. No checkpoint, captured
activation or neural output tensor is copied into this capsule.

All numeric campaigns execute public source
`edf74e0804e965703e8fd12e4fb09f55bad2bef5`, clean, under200MiB/no swap/one CPU.
Peak RSS is93,296–93,756KiB. Forty-nine focused tests pass under150MiB.
Each mode preserves its original source codes/headers and own corresponding
output bits, while the actual repeated source preparations are charged.
The independent auditor checks historical Git sources, counters, aligned
ARG layouts and RESULT traces. Four deliberate counter/capacity corruptions
are rejected; the original full-cache pair still passes the extended auditor.

With the original frozen inputs and pinned checkpoint restored, use fresh
output directories for each SOURCE (`direct`, `column`) and INVERSE
(`early`, `late`):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_streaming_f2_receiver.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --source-mode SOURCE --row-mode INVERSE --im2col-reserve-bytes 524288 \
    --output results/fresh-current-SOURCE-INVERSE
```

Audit each early/late pair with `scripts/audit_row_inverse_traffic.py --early
.../report.json --late .../report.json --output results/fresh-current-audit`.
The source mode must match within each pair. The512KiB extra reservation is
a scenario. Disjoint raw source patches and the declared encoder/provider
scratch remain paid. This is numerical lifetime/counter evidence, not physical
bank service, a new quantization identity or target energy measurement.
