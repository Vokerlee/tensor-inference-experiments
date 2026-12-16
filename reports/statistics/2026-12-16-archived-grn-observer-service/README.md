# Timed credit for directional observation on archived GRN/FC2

This replay charges the [verified directional traces](../2026-12-16-archived-grn-selective-directions/README.md)
against a common wide schedule. Every four-row cohort has the same
prepared K384/N96 projection and one-coordinate reference scale as
the numerical experiment. One array issue takes eight modeled ticks.
A row needs one mandatory tail issue and either two wide or one narrow
head issue. Choosing to run the tail early changes the reduction order;
the numerical experiment uses decoded-real accumulation.

A serial, independent observer models 1,152 primitive operation units
per row for the reference projection and the range, rounding and
residual-energy passes. Each direction adds 256 operation units and
a control step. The hot control supplies read operands without a
timing charge. The charged control adds 3,072 setup bytes and 512
bytes per direction at a stated independent read rate. Matrix-tail
credits hold up to one, two or four partial FP32 vectors (512 B each).
The ordered result stage has dedicated service of eight or sixteen
ticks per vector. The model assumes space for the four activation
rows, quantized codes and observed residuals, and enough of the
separate result memory for the four finished outputs. It does not
model competing clients of those memories.

The wait control does not release any matrix issue before the guided
observer decides. The fixed prefix executes the first available rows'
tails in row order, filling the declared tail credits before scheduling
the heads. Unrestricted schedules are hindsight lower bounds for the
corresponding observation finish time and final row modes. The guarded
control first computes the latest barrier compatible with the wide
deadline after the fixed prefix. It skips observation if setup cannot
finish by that barrier. Otherwise it acquires a prefix of directions
that have time to finish and commits only to the currently certified
subset. A timed all-wide continuation is always available on entry.

## Audited comparisons with the wide deadline

| Policy | Earlier | Equal | Later |
| --- | ---: | ---: | ---: |
| Eager observation, unrestricted matrix issue order | 208 | 94 | 5,530 |
| Guided observation, unrestricted matrix issue order | 222 | 190 | 5,420 |
| Wait for guided observation | 54 | 0 | 5,778 |
| Eager observation with fixed tail prefix | 195 | 107 | 5,530 |
| Guided observation with fixed tail prefix | 210 | 202 | 5,420 |
| Deadline-guarded acquisition | 126 | 5,706 | 0 |

The guard admits observation in 324 of 5,832 settings. Every admission
uses the ready-cohort, hot-read and 4,096-operations-per-issue controls,
with two or four tail credits. In 99 of the 126 winning cases it actually
acquires at least one direction. For a block-1 cohort at 1/32 with four
tail credits and an eight-tick return stage, the guard buys two
directions and saves four issues. The finish is 72 ticks versus 89
when waiting for the same guided decision, and 104 for the wide
baseline. A fixed prefix can also delay the first useful return. In
another block-1 cohort at the same tolerance with a sixteen-tick
return stage, the fixed prefix ends at 104, waiting ends at 93 and
the wide baseline ends at 112.

Query count alone does not determine readiness. In 438 settings the
guided observer is later than the eager observer, which can run all
directions of a row while later rows are still arriving. The prefix
comparison is sensitive to data arrival, read service and output
retirement. For a ready cohort with an array-limited result stage, the
safe barrier is exactly the number of prefix issues times their issue
duration. A charged setup can exceed that window before any direction
is acquired. These are isolated cohort timing-model results; sustained
multi-cohort throughput, real target timing and energy are unresolved.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49771410537)
checks 81 numerical cohorts across 5,832 service settings. It converts
the last return bound to a matrix deadline for each row and checks
feasibility at the reported optimum and one tick earlier. The audit
also checks the latest feasible wide barrier and the final narrowed
subset. The [archive](index.json) contains the traces.
