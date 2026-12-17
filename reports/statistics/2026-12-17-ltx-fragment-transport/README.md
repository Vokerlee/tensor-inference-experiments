# Weight prefetch and vector overlap for encoded convolution

The [resident-context replay](../2026-12-17-ltx-resident-context) holds
RHS loading, matrix execution and inverse work in sequence. This
replay makes their release dependencies explicit for both hardware
implicit im2col and Winograd \(F(2,3)\). It uses the same learned
LTX operand encodings, input-bank model, per-output accumulation
order and FP32 inverse expression in the Winograd branch. It also
applies the transport model to the learned ConvNeXt V2 projection.

## Resources and controls

The earliest-time replay uses a fixed issue order and an LRU slot
assignment. Each load occupies the assigned RHS slot and can begin
only after any victim's final issue retires. Depth 16 allows a weight
load to enter the queue up to sixteen issue instructions ahead of
its consumer. One Winograd result credit holds one completed or
in-progress plane vector through the end of its ordered vector
update. Two credits reserve two 512 B vectors and allow the matrix
and inverse to overlap. Output tiles reserve four persistent FP32
vectors each through spatial return. The replay compares cohorts of
four or eight tiles and preserves their writeback barriers. Input
packet readiness is taken from the existing bank-feeder trace
and held constant across transport policies.

The split mode gives RHS loads and final result writes independent
ports. Shared modes use one service calendar with either four or
eight weight ticks per reserved result tick. A weight miss costs
nine service ticks and a spatial vector costs four result ticks.
The shared schedules reserve those slots and leave unused slots
idle. The serial calibration disables prefetch and overlap and
uses the parent service rules. All 480 matched model timings and
RHS load counts are reproduced. Hardware profiles use selected
geometry anchors and modeled rates.

## Timing reversals

Representative modeled completions at a 16,896 B result budget
follow. The table shows the best of the tested cohort sizes and
legal scratch reservations. Both paths pass relative RMS 1/128 at
the spatial cut. The first three rows use the ordinary RHS limit
of the bank model.

| LTX profile | Transport | im2col ticks | Winograd ticks |
| --- | --- | ---: | ---: |
| Call 1, 1 tick per matrix issue | Serial | 30,978 | 34,035 |
| Call 1, 1 tick per matrix issue | Split ports | 22,020 | 29,727 |
| Call 1, 4 ticks per matrix issue | Split ports | 79,596 | 53,017 |
| Call 44, eight RHS slots, 4 ticks per matrix issue | Serial | 2,285 | 2,445 |
| Call 44, eight RHS slots, 4 ticks per matrix issue | Split ports | 2,042 | 1,604 |

The table uses split input-bank ports. Vector rate is four ops/tick
for call 1 and one op/tick for call 44. Call 1 at four matrix ticks
has serial completions of 88,527 and 70,614 for im2col and Winograd.
With the eight-slot restriction and split transport, timings are
79,596 and 113,253. The extra RHS reloads survive prefetch as service
demand and favor im2col.

With ordinary RHS capacity, all tested transport policies agree
on the winning lowering wherever both pass the spatial cut. Each
wins in 20 of the 40 jointly admissible profiles. Eight-slot
residency produces 26 im2col wins, 13 Winograd wins and one tie
under serialization. With overlapping service there are 24 im2col
wins and 16 Winograd wins. The two reversals and tie resolution
come from the same LTX region under different input-bank and
vector-rate settings. Shared calendars and the split policy agree
on these changes. At the contrast cut no winner changes in this
grid. That cut evaluates numerical quality only. All timing
stops at the spatial write and the two lowering costs remain
compute and dataflow model predictions.

With the same 144 matrix issues in the learned projection, using
two RHS slots and groups of eight output rows reduces modeled
completion from 930 to 777 ticks with split prefetch. Reserving
shared slots at the tested four-to-one ratio takes 1,540 ticks.
In that case infrequent result slots on the bus can dominate the clock
despite weight prefetch.

## Timing information at a phase boundary

A prefix with one RHS key can end with matrix/vector clocks
\((8,10)\) or \((6,11)\), depending on the order of its two
independent jobs. A following four-matrix-tick and one-vector-tick
job makes the two end times 13 and 12. Picking the prefix with the
earlier vector completion therefore loses. Both prefixes have
the same final RHS key and compute the same results.

For an ordered suffix with ready operands, sufficient transient
space and no credit feedback, let \(A\) be the maximum over jobs
of cumulative matrix duration through the job minus cumulative
vector duration before it. Let \(V\) be total vector work. For
initial matrix and vector clocks \((m,v)\), the final time is
\(\max(m+A,v)+V\), by expanding the vector completion recurrence.
If allowable exposures satisfy \(0\le A\le H\), the two endpoint
comparisons dominate throughout \([0,H]\) and are necessary
when both endpoints are allowed. A single scalar \(v\) suffices
for a specific prefix under the condition \(m+H\le v\). Real
trace states still carry slot reuse and result-credit releases
when the suffix can observe them.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49967712724)
at `snapshot/ltx-fragment-transport-v3-20261217` verified
3,859 transport checks, 20,475 suffix formula comparisons and
5,625 finite-horizon dominance comparisons in addition to the
learned trace replay. The evidence manifest binds all three runs,
their overlapping results and 25 frozen source or input blobs.
