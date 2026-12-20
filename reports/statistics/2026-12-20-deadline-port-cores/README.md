# A deadline screen with nonpreemptive occupancy and simultaneous ports

The earlier [compulsory graph cuts](../2026-12-20-compulsory-graph-cuts/README.md)
charge jobs whose legal start-to-finish window lies inside a
selected interval. Here the control keeps that test and the same
dependency propagation. Two refinements consider operations that
necessarily overlap the interval and operations that need several
ports at once. The result is a necessary test before dispatching
a candidate. The replay still verifies the decisions against
the existing calendars.

## Required work on an interval

Process the original dependencies forwards to get an earliest
start r, then backwards from all output obligations to get a latest
finish d. An operation of duration p cannot fit if r + p exceeds d.

For a window [a,b), the time an operation could place before a
or after b bounds how much it must occupy inside. The preemptible
relaxation contributes at least max(0, p − max(0,a−r) − max(0,d−b)).
For an uninterruptible operation, evaluate the overlap of its
length-p interval at starts r and d−p. The smaller overlap is
necessary: the overlap of a sliding interval has no internal
minimum. These tests give one demand per resource. A task holding
several exclusive resources contributes to each of their separate
supply checks. A forward and reverse dependency test provides
the same windows to the three demand checks.

There is also a fixed occupied interval [d−p,r+p) whenever its
length is positive. Two such cores on one port cannot overlap.
An operation requiring several ports needs one common contiguous
slot free of the other operations' cores. The implementation skips
its own core and walks past a conflicting interval to its end.
No gap means that the necessary test can exclude the route.
A gap need not be reachable once other non-core work is scheduled.

The containment control samples 17 release anchors and uses all
latest-finish values as right endpoints. The additional scans
use five release and finish anchors per resource plus the named
obligation times and zero. These finite windows permit false
abstentions. A rejection includes a dependency, interval, core
conflict or operation that cannot fit. The tests have no native
kernel or accuracy assumptions beyond the given candidate graph.

## Held comparisons

- Rebuild the charged layouts and packet formats from the
  [SDXL K-packet experiment](../2026-12-20-sdxl-format-granularity/README.md).
  Its successful simulation digests are rechecked. The known
  earliest waiting result and fastest waiting completion determine
  two deadline vectors, each requesting a one-tick strict improvement
  on the relevant output while preserving the other deadlines.
- Rebuild the exact SANA layouts and all published routes for the
  archived fixed winner's layout family, from the
  [first-QKV and raw-skip screen](../2026-12-20-sana-qkv-route-screen/README.md).
  Preserve both deliveries and the priced common Q/K suffix.
  Check the same deadlines against actual port locks, including the
  declared simultaneous argument and vector uses. The archive's
  fixed winner is chosen before viewing the additional screen.
- Exhaustively enumerate small discrete fixtures and 240 seeded
  DAGs. One fixture can split a job around a pinned operation
  if interruptions are allowed, but has no contiguous placement.
  Another has free slots on both individual ports and no common
  free slot. All archived witnesses and synthetic feasible schedules
  must survive.

The audit still runs the original dispatch policies after the screen,
so that a candidate with a legal witness cannot be counted as a
successful rejection. An unresolved candidate with no tested
witness is not known to be infeasible.

## Result

Each of the 420 candidate calendars was tested against two deadline
vectors. Both the containing-window control and the refined screen
reject the same 242 out of 840 candidate–deadline pairs. Of the
remaining pairs, 17 have a feasible witness under at least one of the
tested policies. The other 581 are unresolved.

| Graph and order | DMA (B/tick) | Candidate calendars | Chain exclusions | Contained-work exclusions | Additional exclusions | Witnessed pairs |
|---|---:|---:|---:|---:|---:|---:|
| SDXL channel-first | 32 | 100 | 12 | 26 | 0 | 0 |
| SDXL channel-first | 128 | 100 | 0 | 76 | 0 | 1 |
| SDXL spatial-first | 32 | 92 | 6 | 32 | 0 | 0 |
| SDXL spatial-first | 128 | 92 | 0 | 48 | 0 | 0 |
| SANA archived cohort family | 32 | 36 | 28 | 16 | 0 | 16 |

Both constructed examples triggered the new checks as intended.
For the 240 seeded controls, exhaustive search found 116 feasible
graphs. All survived. The screen rejected 123 of the 124 infeasible
graphs, all via the baseline. This random generator did not produce
a case requiring the strengthened screen.

Across the five hosted jobs, the full two-deadline screen cost
2.19–6.20 times the CPU time of the tested dispatch policies
combined. This is a within-job comparison of measured phases.
It does not isolate the cost of the containing-window control,
estimate the cost of exact scheduling, or measure accelerator time.
For these layouts the stronger check has no selection benefit.
Reconsider it only for tighter lock windows or new fixed
reservations that create compulsory intervals. Buffer capacity,
conditional release and bank placement require separate checks.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50654631675)
used Python 3.12.16 and NumPy 2.5.4. Its immutable source is
`eb25c60d145af2859273060bdb2da5bfdaca8bdc`, tagged
`snapshot/deadline-port-cores-20261220`. Copy the frozen report
inputs at that revision. Run the following in the repository root.
Use 32 and 128 with each SDXL order and one SANA run. The SANA
route timings come from the archived BF16 profile, whose site
interface transfers 32 bytes per modeled tick.

```sh
python3 scripts/check_deadline_service_screen.py --case sdxl --dma 32 --order channel_first --output sdxl.json
python3 scripts/check_deadline_service_screen.py --case sana --output sana.json
```

[Replay ledger](result.json.gz) contains each job's original
output under its run label, including source hashes, first
available certificates, policy endpoints, and process times.
