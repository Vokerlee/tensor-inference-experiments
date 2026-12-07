# Causal HIGH service, snapshots, exact references and strong routing controls

[index.json](index.json) binds119 complete statistical attachments. Nine service
campaigns retain every context in compressed JSONL, alongside the matched-control
frontier and its complete matched rows. Compressed containers keep their original
bytes, preserving the hashes referenced by the reports. No activation or weight
arrays are copied. The [interpretation](../../2026-12-07-high-service-frontier.md)
explains successful cases, regressions and unvalidated hardware assumptions.

## Executed revisions

| Campaign | Clean experiment revision |
| --- | --- |
| Held register | `6a409d5d` |
| Immutable snapshots | `87840548` |
| Snapshot update limits0/1 | `1f9500e0` |
| Snapshot update limit2 | `61bfbc36` |
| Exact references, direct limits0/1/2/4 | `3719c470` |
| Strong fixed/context-oracle comparison | `7d3a4cca` |

Original commits remain on `origin/dev`. Source tensors, independent affine9
arithmetic checks and context boundaries are inherited from the
[consecutive-source capsule](../2026-12-07-contiguous-high-state/README.md).
The new campaigns replay those same twelve operands without model execution.

## Reproduction

Use the pinned environment and original consecutive source archives. Select
fresh output directories. A held-register run is:

```sh
.venv/bin/python scripts/probe_live_high_service.py \
    --capture results/ltx-contiguous-block0-20261207 results/ltx-contiguous-depth-20261207 \
    --screen results/contiguous-high-full12-20261207/report.json \
    --audit results/contiguous-high-independent-20261207/report.json \
    --output results/fresh-held-service
```

Repeat with `--snapshot-state` for the full snapshot sweep. For additional
snapshot limits0/1/2, also use `--degree-limit`, `--core-scenarios --tiles 128`.
Exact-reference campaigns use `--reference-only --core-scenarios --tiles 128`
and each direct `--degree-limit` in0/1/2/4. These flags preserve the affine9
quantizer and change only execution/reuse routes. Pass all nine fresh campaign
directories to `scripts/summarize_high_service_frontier.py --source ... --output
results/fresh-service-frontier`; missing matched controls are rejected.

Verify this capsule with:

```sh
.venv/bin/python scripts/archive_statistics.py --verify \
    --output reports/statistics/2026-12-07-high-service-frontier
```

## Validation and limits

[Resources](resources.json) and actual [logs](logs/) preserve successful
campaigns and172 passing combined tests. Numerical/replay jobs use200MiB,
zero swap, one CPU and a live2.5GiB Windows-host disk guard. There are no
memory cap events, OOM or kills. Torch-importing combined tests use3GiB,
zero swap, two CPUs and a live4GiB guard. No new models or tensor copies.

Calendar tests check release times, dependencies and declared resource overlap;
signed-weight timed unit replay checks retained/snapshot/reference dataflow.
The source corpus was independently verified earlier. This is not an
independent physical schedule/energy validation of every new service outcome.

Periods are abstract ticks. The dispatcher is fixed, contexts are cold and
drained, and FIFO accesses are independent. Their required occupancy/traffic
is retained, but real output-port/bank arbitration is not simulated. Best fixed
thresholds are selected on development data; best-per-context selection is an
offline oracle, not a cheap deployed policy or global optimality proof.

Exact-reference sharing removes arithmetic-register/copy dependencies, but
still needs signature comparison, row references, retained FIFO entries and
physical access bandwidth. References to old products remain leased until
the next source comparison as well as all output consumers. Proposed ARG
queues and the2MiB arena scenarios are alternatives, not assertions about
an implemented device. No whole-model speed, task accuracy or energy result
is established by these conditional service records.
