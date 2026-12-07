# Compact range/carry source composed with streamed F2 receiving

[index.json](index.json) preserves seven complete reports: two discovery smokes,
one early intermediate campaign, two canonical twelve-operator campaigns,
one independent audit and one verification summary. [evidence.json](evidence.json)
binds43 source/test/log/resource attachments. Two failed attempts are retained
verbatim inside the verification supplements, with exit1 metadata; their saved
status `running` does not mean they are still executing or complete.

Canonical early/late campaigns execute clean public source
`25f49eebf9a5351f031fcd8d9a187e0f36250069`, under200MiB/no swap/one CPU.
Peak RSS is108,020/107,952KiB. All source codes, scales, centers, decisions,
integer products and source-scaled intermediates match the original hybrid.
Late accumulation matches all twelve original final outputs bit for bit;
early inversion matches its own explicit FP32 graph but none of those final
outputs. Sixty-seven affected tests pass. No captured tensor, checkpoint or
neural output is copied here.

With original hashed inputs/checkpoint restored, use fresh output directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    scripts/probe_compact_hybrid_receiver.py \
    --source results/common-k-full12-v3-20261207/report.json \
    --weights results/winograd-post-precision-v2-20261205/report.json \
    --hybrid results/range-carry-precision-20261206/report.json \
    --row-mode late --im2col-reserve-bytes 524288 \
    --output results/fresh-compact-hybrid-late
```

Repeat with `--row-mode early`. Run `audit_compact_hybrid_receiver.py --early
.../report.json --late .../report.json --output results/fresh-hybrid-audit`.
The512KiB extra reservation is a scenario. Native integer support, physical
ports, chip cycles/energy and complete-network quality are not established.
The unchanged source reference still pays two division-based encodings.
All hardlinked evidence is immutable; reruns require new directories.
