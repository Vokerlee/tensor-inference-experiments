# Resident weight fragments and transient result storage

This replay compares implicit im2col with spatial Winograd \(F(2,3)\)
on the same encoded LTX convolution regions. It extends the
[bank and receiver comparison](../2026-12-17-ltx-lowering-receiver-comparison)
and the [inverse-state schedules](../2026-12-17-ltx-inverse-state-schedule).
Both paths use prepared INT8 matrix operands and emit FP32 vectors of
128 lanes. Implicit im2col feeds window packets directly to the matrix
unit. Winograd feeds transformed packets and applies a vector inverse
to the completed plane products. The retained values, bandwidth and
last spatial write time are modeled for both paths.

## Weight loads and open partial sums

An output is open after its first K fragment and before its last.
The exact solver counts loads with initially empty RHS residency, no
partial spills and prescribed K order per output. It verifies against
60 independently labeled small controls. Contiguous full-K cohorts
match the optimum in all 588 dense settings in the enumerated grid.
With one RHS slot and \(K>1\) common fragments, one residency interval
serves at most \(s\) outputs, where \(s\) is the open-output limit.
For \(B\) outputs, scheduling cohorts of size \(s\) attains
\(K\lceil B/s\rceil\) loads. With all \(K\) fragments resident,
one transient accumulator suffices and the load count is \(K\).

Sparse supports change the frontier. Across 420 dense or sparse
support patterns with four outputs and up to three RHS keys, a rolling
schedule strictly improves on the best disjoint cohorts in 24 settings.
A longer family assigns one output to each edge of a cycle of RHS keys.
With one RHS slot and two partial slots, ascending traversal keeps
one bridge partial open and loads each key once. Every nontrivial
cohort cut crosses at least two keys, which cannot both remain in the
single RHS slot. For cycles of length 4 through 8, the exact optimum
is \(K\) loads and the cohort optimum is \(K+1\).

## FP32 Winograd completion under a storage budget

A batch of eight spatial tiles retains 16,384 B of spatial results.
Completing a tile's current plane before moving to the next tile allows
the K accumulation to use a shared 512 B scratch vector. This requires
16,896 B total. The earlier exact private reservation uses 20,480 B
for eight tiles. The shared path preserves each scalar's ascending K
order and the same FP32 spatial inverse expression. At each plane
boundary it may choose a new transient subgroup size. The admissible
sizes leave identical outgoing LRU state and complete the same work.
Within the serialized schedule and a fixed spatial batch, choosing the
earliest completion at each boundary minimizes final completion time.
This phase selection improves on fixed scratch in 30 of 120 profiles
at both 16,384 B and 16,896 B, by at most 231 and 762 model ticks.

The example below uses call 1, region 0, with 1,024 input and output
channels, split bank ports and four vector operations per tick. The
budget is 16,896 B. Each entry gives the last spatial write in model
ticks. Matrix issue time is an input to the model.

| Path | 1 tick per matrix issue | 4 ticks per matrix issue |
| --- | ---: | ---: |
| Implicit im2col | 30,978 | 88,527 |
| Winograd with mixed-precision inverse state | 33,849 | 70,692 |
| Winograd with a fixed shared FP32 scratch reservation | 34,035 | 70,614 |
| Winograd with per-plane FP32 scratch selection | 33,849 | 70,428 |

At four ticks per issue, the fixed shared path has twelve K fragments
per plane. Restricting RHS residency to eight blocks increases its
loads from 1,536 to 12,288 and its completion time from 70,614 to
166,734 ticks. The comparison uses the same eight-tile schedule and
counts a 33,280 B transfer per missed block. With a strict 16,384 B
total budget, the best tested full-width Winograd schedule finishes
at 81,117 ticks and implicit im2col at 88,527 ticks.

For numerical admission, compare relative RMS against the same
reference for the spatial cut and the diagnostic contrast cut at
1/128. In the example at four ticks per issue, mixed Winograd passes
at the spatial cut. The FP32 Winograd and implicit im2col paths also
pass at the contrast cut. Across all profiles at 16,896 B, the
spatial cut admits both lowerings in 40 profiles, with 20 timing wins
for each. Only im2col passes in 48, and neither passes in 32. The
contrast cut admits both in eight profiles, with four timing wins for
each. Only Winograd passes in 16, and neither passes in 96. These
counts reflect 15 geometry anchors crossed with service parameters.
The contrast is a diagnostic continuation. Its own execution time is
outside the spatial completion clock. Prepared operands, the existing
input encoding and the phased execution model follow the parent
archives. The replay measures modeled service and traffic.

## Transfer to standalone GEMM

The [learned ConvNeXt V2 projection capture](../2026-12-17-learned-gemm-causal-scales)
supplies 48 rows of a 768-to-128 projection, with three K fragments.
The exact schedule with one open result and respectively one, two or
three resident RHS fragments takes 144, 73 or 3 loads. In all three
cases the compute count stays at 144 matrix issues. Eight open results
change those load counts to 18, 10 and 3. The projection's numeric
admission is inherited from the capture. The transfer evaluates
scheduling only and counts no additional network arithmetic.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49966109376)
ran on a CPU with bounded memory. Its immutable source tag is
`snapshot/ltx-resident-context-v6-20261217`. The archive contains the
full grid and exact schedules. The manifest binds it to the last run,
prior runs and 21 source and input blobs. The fourth run stopped at a
missing import before emitting a capsule. The corrected fifth run
verified the same preceding results and added the per-plane schedule.
