# Producer-grid first-operator evidence

One complete CPU probe uses the first previously captured SANA latent and the
first 128 output channels of `decoder.conv_in`. It is not a decoder-quality
evaluation. The archive preserves one full JSON report, 21 output containers
and the log; byte-identical controls share stored files. `evidence.json` maps
every logical attachment and checksum. Captured inputs and model weights are
regenerable inputs whose fingerprints remain in the report.

Source snapshot: pushed tag `snapshot/producer-grid-probe-2026-11-30` at
`3af8e4c2f4d5040456e06f81cde07daca371ed66`. Run:

```sh
.venv/bin/python scripts/probe_producer_grid.py \
    --inputs results/decoder-inputs-20261123 --count 1 \
    --outputs 128 --tile-batch 16 --output results/producer-grid-replay
```

Verify and restore into a new destination:

```sh
.venv/bin/python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-11-30-producer-grid-input --verify
.venv/bin/python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-11-30-producer-grid-input \
    --restore /tmp/producer-grid-restored
.venv/bin/python scripts/report_producer_grid.py \
    --report /tmp/producer-grid-restored/producer-grid-input-20261130-discovery/report.json \
    --output /tmp/producer-grid-cases.csv
```

The independent audit checks all 20 original-reference metrics and 12 matched
floating-transform comparisons. No source-grid storage, transfer schedule or
hardware energy was physically measured.
