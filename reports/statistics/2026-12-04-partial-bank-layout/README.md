# Bank layout and finite store-service evidence

The complete 24-case replay retains 360 mode ledgers, 240 numerical bank
layouts and 2,160 finite-service traces. Its independent audit reconstructs
all 240 lane-byte streams and checks queue feasibility and earliest admission
for all 2,160 traces. Both campaigns completed successfully.

This capsule contains reports, deduplicated trace arrays and logs. It reuses
[the original integer partials](../2026-12-04-integer-partial-codec/README.md)
without copying that larger capsule. Inputs are four selected rows per call
in four LTX transformer projections, three sampled invocations and two
rounding controls. Candidate traversal orders are hypothetical, not captured
full hardware output traces. Writer-service ticks are assumptions, not chip
cycles; readers, energy and synthesis are outside the experiment.

Producer source: `eb659bcce69598f745618e30f6c34b8299c65101`.
Independent auditor: `77a3de24f0d3b01656e03b3f1cd9d24cfcee268d`.

```sh
.venv/bin/python scripts/probe_partial_bank_layout.py --help
.venv/bin/python scripts/audit_partial_bank_layout.py --help
.venv/bin/python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-04-partial-bank-layout --verify
```

The reports preserve source hashes, per-call classes, stream lengths,
transaction events and admission timelines, including unfavorable layouts.
No checkpoint download or new neural-network inference was performed.
