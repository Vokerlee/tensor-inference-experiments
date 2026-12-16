# Capacity and service certificates for mixed LTX cohorts

The study reuses the [causal LTX lookahead model](../2026-12-16-ltx-lookahead-live-state/README.md).
An outgoing cohort can use exact retention, immediate encoding,
raw lookahead, encoded lookahead, or one of the two hybrid
policies. One assignment applies to each cohort's full eight
panel sequence. It repeats across the stripes, with the
forward and reversed panel orders checked separately where
both occur. The producer order, stage scratch, and ARG/RESULT
caps remain fixed. The admissibility tests within each policy
still apply to the actual prefix order.

The selected grid is near the 2 MiB RESULT boundary. It
includes settings at tolerance 1/32 or 1/64 with at most
12 cohorts and at least one nonexact uniform policy's
peak within 144 KiB of capacity. It retains direct, spatial
Winograd, and the quarter-mixed Winograd producer settings
that satisfy these conditions.

## What is minimized

Compile the bytes contributed by each policy at each ownership
event, including its conversion overlap. A complete assignment's
peak is the maximum across events of scratch plus the sum of
the chosen cohort contributions. At a search prefix, the sum of
the per-event minima of undecided cohorts is a lower bound,
since a real continuation must use the same choice at all
events. A finished assignment is the upper witness. The
independent controls include a pair of mutually exclusive low
occupancies that makes the per-event relaxation optimistic.

The service search additionally bounds each panel phase
from below using the sum of epoch durations and total
compulsory link and vector work, including any next-context
preparation. It retains a separate serial charge when the
second context cannot fit. A replay with the fixed prefetch
rule gives the upper time witness. The bound assumes allowable
overlap can occur without the kernel's detailed prefetch
dependencies, so some time intervals remain open. The
search evaluates both zero and 16 abstract vector service
tokens per declared receiver action.

The per-event reservation test checks a replacement against a
complete feasible fallback. In this experiment the memory
profiles come from complete captured row replays. The
assignment therefore establishes what is feasible within the
fixed family. Deploying a causal controller would require
available upper profiles, certified late decisions, or a
backing-store spill contract.

## Results

- The minimum peak is certified for all 24 selected settings.
  Seven improve on the best single policy, by up to 12,644 bytes.
  Twelve settings fit the declared banks and twelve are excluded
  by the capacity optimum. The extra cohort choices do not
  move any of these 24 across the capacity boundary.
- At zero vector token charge the uniform best time matches
  the best mixed witness in all 12 feasible settings. The
  lower bound certifies that time in eight of them.
- At 16 tokens ten mixed plans finish sooner than the best
  feasible uniform policy. The bounded search improves four
  of the preceding time heuristic's witnesses. Four out of
  12 time intervals close, including two strict improvements.

For the mixed Winograd setting with a four-site stripe, 16
calls, an eight-unit cohort, tolerance 1/32 and four-byte raw
staging, the best uniform fit takes 1,662,464 model ticks at
the 16-token charge. Four exact cohorts and four immediately
encoded cohorts take **1,318,400** ticks. The service lower
bound attains the same value. In a spatial Winograd setting
with four sites and 16 calls at tolerance 1/64 and two-byte
raw staging, the uniform fit takes 1,814,016 ticks and
the best mixed witness takes 1,469,952. Here the lower
bound is 1,109,760 ticks, so the upper witness leaves
unresolved improvement.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49868296341)
checks 256 exhaustively enumerated small controls and
independently replays every zero-charge uniform comparison
against the parent archive. It also replays the fastest
feasible uniform plan when selecting the charged comparison.
The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49867653516)
checks capacity and a time heuristic. The [second run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49868165217)
adds the service bound and search. The final run adds the
serial-preparation control and includes the unhidden context
case explicitly. All logs and cases are in the [archive index](index.json).
The times and sizes are conditional scheduling quantities and
do not establish device throughput, energy, or task accuracy.
