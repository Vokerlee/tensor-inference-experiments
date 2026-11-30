# Output quantization and speculative retirement evidence

The complete clean-source report, all 196,608 vector-event records, generated
partial vectors, canonical INT8 codes/scales and reconstructed outputs are
preserved with hashes. The operator source commit is e0dd059428753d1404f2cb9f1df463beb9ab7702.
Model weights and input captures remain separately pinned regenerable inputs.
The producer uses CPU execution; cycle parameters are explicit assumptions.

```sh
.venv/bin/python scripts/report_output_quantization.py \
    --archive reports/statistics/2026-11-30-output-quantization \
    --output results/output-quantization-tables
```

This auditor uses NumPy and saved arrays to verify canonical bins/codes,
reconstructed outputs and aggregate errors. It independently checks delayed
stream state, replay events, raw capacity, stalls and the current-max baseline
schedule. Its event checks validate the declared model, not a physical circuit.
Use archive_selective_reference_evidence.py --restore to restore every original
JSON and byte-exact attachment into a fresh directory.
