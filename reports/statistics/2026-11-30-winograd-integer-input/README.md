# Integer spatial-input Winograd evidence

Two complete exploratory SANA decoder runs reuse the same previously captured
input. Both modify 24 eligible convolutions with at least 128 output channels;
other operations retain their original implementation. The original case is
bit-identical across these runs. This is one input condition, not nine samples.

`index.json` preserves full report payloads and their checksums. `evidence.json`
maps 18 logical attachments to byte-exact output arrays, prepared-weight arrays
and logs. Identical attachments may share one stored file.

Source snapshots are pushed Git tags:

- `snapshot/winograd-integer-input-v1-2026-11-30` at `cf002bd256859ad8a3cf2ff67d2766bbf7a162d1`;
- `snapshot/winograd-source-alignment-2026-11-30` at `223a9aeb0bd1d9ae0a974a654caa3f98b151d1d5`.

The reports retain environment, checkpoint/input hashes and numerical settings.
Model checkpoints and captured input tensors must be restored separately using
their recorded provenance; the archive preserves outputs, not those inputs.
No weight redistribution is implied by preserving scale arrays.

Verify checksums and restore the logical result tree:

```sh
.venv/bin/python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-11-30-winograd-integer-input --verify
.venv/bin/python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-11-30-winograd-integer-input \
    --restore /tmp/winograd-input-restored
.venv/bin/python scripts/report_winograd.py \
    --archive reports/statistics/2026-11-30-winograd-integer-input \
    --output /tmp/winograd-input-tables
```

Restoration requires a new destination. Recomputed output metrics are audited
independently from the producer. Conditional transfer tables model alternative
materialization edges and cannot be summed as a measured fused schedule.
