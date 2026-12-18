# Future-consumer admission from archived profiles

Protocol fixed before the new replay. The comparison reuses exact archived
service records. GRN predicts that counting all live state eliminates some
choices previously feasible under a record-pool quota and that a selector
trained on the other two blocks can capture some of the oracle gain. It may
regress on the held-out block. Treat any regression as evidence against a
transferable route-selection guarantee. Wan predicts that early removal of
frames with no reader saves substantial writes, yet cannot fit at 64 MiB
and that delaying the surviving encodings increases the peak. LTX contrasts
the same exact request with early and late disclosure. No fresh model runs.

## Results

The GRN cap includes the record pool and named live scratch and return slots
from the source service model. Common weight storage and some counters lie
outside that model. Rank routes by feasibility and then finishing tick.
The held-block policy uses only the other two blocks for that service tuple.
It changes route when it dominates raw on both and improves on at least one.
The oracle sees the target block and exact modeled timings. The best
unconditional fixed route at each feasible cap is raw/reuse.

| Cap | Raw feasible | Held-block feasible | Oracle feasible | Held-block wins and regressions | Oracle wins | Saved ticks held-block / oracle |
|---|---:|---:|---:|---:|---:|---:|
| 32 and 36 KiB, each | 0/48 | 0/48 | 0/48 | 0, 0 | 0 | unavailable |
| 40 KiB | 0/48 | 0/48 | 0/48 | 0, 0 | 0 | unavailable |
| 48 KiB | 48/48 | 48/48 | 48/48 | 6, 0 | 8 | 583 / 635 |
| 64 KiB | 48/48 | 48/48 | 48/48 | 21, 0 | 21 | 796 / 796 |

At 40 KiB, 16 profiles show a finishing route that would be admitted if
only record-pool capacity were compared. These all exceed the common cap.
At 48 KiB the successful switches save between 83 and 106 ticks per
profile before any additional dispatch cost. At 64 KiB the range is one
to 106 ticks. The raw total is 93,684 ticks in each of the feasible sets.
These are aggregate model ticks across different parameter configurations.
They do not estimate the timing distribution of a workload. The selection
can be applied at compile time if the service tuple is known.
The archived tests previously examined these blocks. The held block is
withheld from selection only. Zero regressions are an observation.

Across 84 Wan call boundaries per clip, skipping publications after the last
reader lowers live bytes in 28 cases. The 4-bit policy avoids 52,852,736 B
of payload writes and lowers the peak by only 268,288 B. It still exceeds
64 MiB by 8,886,272 B. At 6 bits the remaining excess is 35,231,744 B.
Delaying the encoding of live frames until first use raises the modeled
after-call peak by 64,389,120 B at 4 bits. Both clips share the same graph
topology and size results. Original packed and expanded receiver equality
is established by the archived source. No newly altered pixels were evaluated.

LTX compares im2col and Winograd with the same exact late request and unchanged
ordinary FP32 backing. Knowing the requested panel early lowers peak backing
from 131,072 B to 16,384 B on both routes, with the exact same 1,720,320 B
of realized late output over the compared profiles. This control is based
on an added diagnostic branch. The native late-demand example is Wan.

Compare via [bounded replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50301686839).
The first run also succeeded and excluded the final fixed-route
and switch-margin summaries. The script checks source hashes,
matched LTX traffic, Wan peak reconstruction and record counts.
Use the report directory's replay.py with --output and a fresh path.
The zipped result records the rows selected and the original service
fields. Restore the hosted log with scripts/research_log_archive.py.
