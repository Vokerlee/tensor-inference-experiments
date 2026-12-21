# Find an experiment by the decision it changes

Read one row, then the report behind it. The [day catalogue](../catalogue/README.md)
connects inputs and follow-ups. A file, a report and a replay can describe one
experiment. Count independent captures only after checking their provenance.

## What survives across cases?

- **Quality.** The next operation determines which errors matter. Test a shared input against every required reader before discarding it. [Precision](topics/precision.md) · [Receiver](topics/receiver.md) · [Decision](topics/decision.md)
- **Resources.** A cheaper kernel can move the bottleneck to observation, transfers or vector work. Verify the whole schedule. [Matrix](topics/matrix.md) · [Convolution](topics/convolution.md) · [Sparsity](topics/sparsity.md) · [Schedule](topics/schedule.md)
- **Transfer.** A bound that depends on one layout or reader order may vanish when either changes. Identify the common constraint before proposing hardware. [Memory](topics/memory.md) · [Attention](topics/attention.md) · [Workload](topics/workload.md) · [Methods](topics/method.md)

These are implications of the linked comparisons. Each topic begins with
a bounded conclusion, its limit and two records. Read those before the table.

| Question | Where to start | What to check before reuse |
|---|---|---|
| Can an observation change a decision in time? | [Decision](topics/decision.md) · [Methods](topics/method.md) | When the answer arrives and which execution it covers |
| Does local error survive the next operation? | [Precision](topics/precision.md) · [Receiver](topics/receiver.md) | Reference, receiver, rounding, fallback and task tolerance |
| Does saving arithmetic remove work? | [Matrix](topics/matrix.md) · [Convolution](topics/convolution.md) · [Sparsity](topics/sparsity.md) | Padding, transforms, vector work and issue slots |
| Is the bottleneck specific to one mapping? | [Memory](topics/memory.md) · [Schedule](topics/schedule.md) | First and last consumer, concurrent storage and mandatory port work |
| Does the prediction transfer? | [Attention](topics/attention.md) · [Workload](topics/workload.md) · [Model cards](../../models/README.md) | Input identity, graph structure and which choices were frozen |

## Reading order

- **P1** — reviewed starting points with a finding or comparison to inspect.
- **P2** — a record used in a comparison or the limitations register.
- **P3** — a more specific report. Use it for a matching question.
- **P4** — data or a supporting archive without a narrative entry point.

These are reading priorities. A failure can be P1. The role identifies the
use of the record. A **foundation** probes a general rule, an **application**
maps it to a workload, a **case** isolates one setting, and an **artifact**
holds supporting files. For migrated records the role and primary topic
are suggestions from titles and paths. The basis column distinguishes
editorial review from a guide link (comparison or limits), title or files.
Search across topics when an operation serves several purposes.

## Small queries

From the repository root, results default to five. Use terms together,
then follow the matching path. Each query reads the topic tables only.

```sh
python3 scripts/find_reports.py --topic memory --summary
python3 scripts/find_reports.py --topic memory --priority P1
python3 scripts/find_reports.py winograd --role application --limit 3
python3 scripts/find_reports.py --basis limits --offset 5
python3 scripts/find_reports.py --counts
```

## Adding a record

1. Follow the [report protocol](../README.md#adding-a-report) and identify the earlier
   control, the change in assumptions, the result, its limits and what would reopen it.
2. In exactly one topic table insert one row per dated catalogue entry.
   Copy a row at the appropriate priority. Use the full directory or file
   name as its label and link its README, file or directory. Use **reviewed**
   for new entries. Write one concrete finding or decision in 8–200 characters.
   P4 descriptions identify the associated study. Keep a negative finding
   as discoverable as a positive one. Maintain priority order within each table.
3. Stage the rows, data and reports. Run `python3 scripts/report_catalogue.py`,
   stage its output and run again with `--check`. The check rejects missing,
   duplicate and misdirected entries. Peer review verifies the scientific judgment.
   Search for the changed item and confirm that the next reader can reach the evidence.


## Revising a finding

When a result changes the evidence, check the topic finding, its limit
and the cross-topic implication above in that order. Change only affected
claims. Cite the case that changed the conclusion and preserve the earlier
control. If both agree, retain the existing synthesis. Record any untested
assumption that prevents applying the result elsewhere. The first three
paragraphs should answer the question even when the table grows.
