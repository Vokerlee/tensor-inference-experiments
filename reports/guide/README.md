# Find an experiment by the decision it changes

Read one row, then the report behind it. The [day catalogue](../catalogue/README.md)
connects inputs and follow-ups. A file, a report and a replay can describe one
experiment. Count independent captures only after checking their provenance.

## What survives across cases?

| Branch | Finding | Questions below it |
|---|---|---|
| [Quality](quality.md) | Safe choices depend on both the receiver and when information becomes available. | Precision, decisions, nonlinear receivers |
| [Resources](resources.md) | A change that saves local work may move the bottleneck to another operation. | Matrix, convolution, sparsity, schedules, memory |
| [Transfer](transfer.md) | A shared operator name does not guarantee common readers or resource costs. | Workloads, attention, validity of comparisons |

Follow one branch to the relevant finding, limit and two supporting records.
For more detail choose a collection by role and workload. Each collection
holds at most 30 entries. Use [model cards](../../models/README.md) for
input identity and the [limitations register](../limitations-and-negative-results.md)
for historical exclusions.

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
then follow the matching path. Summary queries stop at the selected branch or topic. Record queries read only index pages.

```sh
python3 scripts/find_reports.py --branch resources --summary
python3 scripts/find_reports.py --topic memory --summary
python3 scripts/find_reports.py --topic memory --priority P1
python3 scripts/find_reports.py winograd --role application --limit 3
python3 scripts/find_reports.py --basis limits --offset 5
python3 scripts/find_reports.py --counts
```

## Adding a record

1. Follow the [report protocol](../README.md#adding-a-report) and identify the earlier
   control, the change in assumptions, the result, its limits and what would reopen it.
2. Insert one row per dated entry in the appropriate collection below
   `topics/<topic>/`. At 30 entries start a new page named
   `<role>-<mechanism>.md` and link it from `topics/<topic>.md`.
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
and the parent branch in that order. Mirror the finding in the branch table. Change only affected
claims. Cite the case that changed the conclusion and preserve the earlier
control. If both agree, retain the existing synthesis. Record any untested
assumption that prevents applying the result elsewhere. The first three
paragraphs should answer the question even when the table grows.


## Retiring an interpretation

If a finding ceases to apply, keep its dated evidence and catalogue
paths. Record the displaced claim, cause, earlier revision and reopening
condition in the [limitations register](../limitations-and-negative-results.md).
Update the current synthesis and any affected parent findings. A retired
experiment need not remain on the front page. Check the original control
and the recorded reopening condition before running it again.
