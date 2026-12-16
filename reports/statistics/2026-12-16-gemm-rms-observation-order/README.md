# Reorder tiles or read statistics ahead of a precision decision

The [fixed-order experiment](../2026-12-16-gemm-rms-wide-observation/README.md)
found a 4-bit GEMM case in which a terminal RMS certificate used a
wide tile's observation after the narrow tile had already issued.
This experiment tests two ways to move the observation before the
decision. All menus are checked with the causal prefix certificate
and the same residual and RMS receiver.

- **Reorder full tiles.** Permute the four GEMM tiles and their
  observations. The numerical result retains each row's logical
  identity. The timing graph can reuse the equivalent sequence of
  physical precision and observation masks because the four tiles
  have identical service geometry. This assumes random access to
  ready inputs and storage addressed by logical output identity.
- **Read statistics early.** Keep the ordinary GEMM tile order
  and schedule the selected wide-tile scans before regular reads.
  Each extra read occupies the existing read port and a raw staging
  slot until observation completes. The normal read is still
  charged. The narrow tile's observation starts only after the
  earlier observations finish on the serial observer.

The controls retain sixteen saved SANA and LTX cohorts, two
result-frame capacities, three observation latencies and two link
calendars. We verify the entire numerical permutation menu and
compile every early-read plan that is causally admitted in any
cohort. Each best-speed comparison uses the lower bound across
all fixed-order causal masks and a verified schedule from the
changed menu.

| Code width | Strictly faster with full tile reorder | Strictly faster with early reads | Recovers a faster terminal witness with reorder / early reads |
| --- | ---: | ---: | ---: |
| 4-bit | 18 / 192 | 9 / 192 | 9 / 6 |
| 8-bit | 18 / 192 | 0 / 192 | 0 / 0 |

For the positive-filter LTX-256 cohort with observation cost 8,
one result frame and calendar `FFFFR`, both changes recover the
194-tick period from the terminal test. The best original causal
period is 202 ticks. Both new periods meet their cycle lower
bounds. The full reorder computes logical tiles in order
`2, 4, 3, 1`. The early-read path keeps `1, 2, 3, 4`, adding
a separate read of tile 4 before the usual reads. Both paths
certify narrowing tile 3 using an observation from tile 4.

## Can the source deliver data early enough?

For each selected timetable we derive the slowest compatible
serial producer of input tiles in canonical order. The first
physical read of a tile fixes its publication deadline.
A circular backing source slot can be reused after its last
read ends. Unrolling the producer recurrence over its repeating
groups gives a bound on producer service time per tile. The
auditor also checks the bound by replaying the producer
recurrence at the bound and at a strictly larger service time.

For the same LTX witness, all times below are model ticks. A
larger permissible service time means the source can deliver
tiles more slowly and still meet all read deadlines.

| Chosen timetable | Period per input group | Maximum producer service time with one source frame | With two source frames |
| --- | ---: | ---: | ---: |
| Fixed order | 202 | 30 | 50.5 |
| Full tile reorder | 194 | 11 | 48.5 |
| Early read of tile 4 | 194 | 5.5 | 48.5 |

With one backing source frame, a producer taking 8 ticks per
tile supports the selected reordered timetable and misses a
deadline in the selected early-read timetable. With two source
frames both timetables are compatible with that producer.
These are feasibility results for the selected offsets. They
leave open whether a different early-read schedule could
accommodate a slower producer at the same rate.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49788098287)
checks 21,936 permutations, 2,839 early-read choices, 1,050 new
timing graphs, 2,100 repeating schedules and 2,304 producer
bounds. The [archive index](index.json) records the verified
inputs and outputs. The experiment evaluates fixed schedules on
saved inputs under assumed services and an exact-lattice
receiver. It does not measure chip time, energy, native
reduction rounding or the cost of output address reordering.
