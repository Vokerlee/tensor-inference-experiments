# Exact fields and finite prepared-code observer

Five complete compressed reports preserve both conservative and tagged-reuse
controls, all numerical summaries, every scenario and all synthetic-tail traces.
The final grid has480 profiles/4,241,400 source-read events. Every one of the240
original conservative profiles remains exactly unchanged after removing the
new false contract flag.

- [Index](index.json): original paths, compressed and decoded hashes.
- [Evidence](evidence.json): historical sources, parent/NPZ identity and resources.
- [Conservative profile](results/integer-observer-stream-20261208/report.json.gz)
  and [audit](results/integer-observer-stream-audit-20261208/report.json.gz).
- [Expanded profile](results/integer-observer-stream-v2-20261208/report.json.gz)
  and [audit](results/integer-observer-stream-audit-v2-20261208/report.json.gz).
- [Summary](results/integer-observer-stream-summary-20261208/report.json.gz) and
  [summary source](source/summarize-integer-observer-stream-20261208.py).

Full native event sequences are deterministically reproducible from the contract
and group lengths. Their SHA-256 hashes and complete per-group ready times are
retained; the independent clock-step implementation reconstructs every event.
Synthetic-tail sequences are also stored in full. One complete native numerical
statistic vector is retained per campaign, with all255 scalar code-field entries.
No hidden activation or network output was generated.

From the experiment root, with the existing pinned dependencies and suitable
memory/disk limits:

```sh
python scripts/profile_integer_observer_stream.py \
    --packet-report reports/statistics/2026-12-04-spatial-joint-source-costs/spatial-joint-p1536-packets-20261204/report.json.gz \
    --output results/integer-observer-stream-replay
python scripts/audit_integer_observer_stream.py \
    --profile results/integer-observer-stream-replay/report.json \
    --output results/integer-observer-stream-audit-replay
```

Use new output directories. All inputs are already tracked; weights are not
needed. Actual V1 execution source is `92ac45c5`; V2 and summary source is
`a78ac61a`. Source hashes are preserved separately from later documentation-only
edits. The final focused suite passes81 tests, including seven damaged trace,
resource or symbolic-prefix cases.

These are known lookup/interleaving controls, not a new quantization method.
Input codes, descriptors and bank contents are prepared. Range scans, source
encoding, descriptor fetch/setup, refill, exponent alignment, selection and
consumer scheduling remain outside. Logical table contents/staged fields are
not mapped area or total controller state; arbitration, address/control logic,
clocking and physical ports require implementation. Source-service opportunities
are neither chip clocks nor full-model speedup or energy estimates.
