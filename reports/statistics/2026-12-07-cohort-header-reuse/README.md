# First-panel affine header reuse evidence

[index.json](index.json) preserves four complete twelve-operator campaigns,
three independent audits (including the earlier local-header column pair),
and one verification summary. [evidence.json](evidence.json) binds twenty-three
source/test/log/resource/negative-control attachments. No checkpoint, captured
activation or neural output tensor is copied into this capsule.

Numeric campaigns execute clean public source
`74cc847bd114f8604118a1e05fa790fcd33223fd` under200MiB/no swap/one CPU each.
Peak RSS is93,432–94,056KiB. Sixty affected NumPy tests pass under150MiB.
Each mode preserves its original source rows and corresponding output bits.
The header component retains only current-cohort scales/centers; no historical
input or model calibration supplies its ranges. Later encoder and consumer
header reads are counted separately.

With original inputs and the pinned checkpoint restored, use fresh output
folders for each SOURCE (`direct`, `column`) and INVERSE (`early`, `late`):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_streaming_f2_receiver.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --source-mode SOURCE --row-mode INVERSE --header-mode cohort \
    --im2col-reserve-bytes 524288 --output results/fresh-headers-SOURCE-INVERSE
```

Audit each early/late pair with `scripts/audit_row_inverse_traffic.py --early
.../report.json --late .../report.json --output results/fresh-header-audit`.
The source and header modes must match within each pair. The512KiB extra
reservation is a scenario. Physical SRAM ports, encoder implementation, target
latency/energy and complete-network quality are outside this numerical proof.
