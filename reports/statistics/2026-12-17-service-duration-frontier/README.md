# Hardware im2col and Winograd with mixed-duration matrix issues

Compare two hardware lowerings of the same kind of 3 × 3 convolution.
Both use the same modeled array interface. Banked im2col gathers spatial
windows and accumulates their partial results. Winograd prepares transformed
tiles, feeds their coordinate products to the array, and reconstructs the
output in the spatial domain. The model accounts for each lowering's
own raw lifetimes, publication calendar, matrix issues, and downstream
return and epilogue. It uses two adjacent captured LTX tiles and synthetic
filters from the [banked replay](../2026-12-16-banked-compact-observer).
Its times and capacities describe the replayed interface.

## Controls

Each logical packet covers 256 reduction lanes. The BF16 route issues two
K128 chunks. The INT8 route issues a single K256 chunk. Each issue carries
256 bytes on the LHS and has the same 128-lane FP32 result interface.
Combining these assumptions with the archived precision masks gives four
controls.

| Mode | Bytes per selected packet | Issue ticks per selected packet | Descriptor gate |
| --- | ---: | ---: | --- |
| Wide | 512 | 2 | None |
| Gated wide | 512 | 2 | Yes |
| Packed serial | 256 | 2 | Yes |
| Compact | 256 | 1 | Yes |

The packed serial mode isolates the effect of stored bytes. The last three
modes use identical releases and reserve four 64-byte metadata slots.
The fixed input read calendar is shared within each profile. The latest
allowed publication of each packet is also shared across all four modes
for a given descriptor service rate. The modeled return and epilogue
occupy independent FIFO stages for 8 and 4 ticks per im2col tile and
32 and 16 ticks per Winograd tile. Dedicated in-flight registers, result
storage, and the RHS are outside the joint raw/prepared byte cap. Descriptor
traffic is counted separately from LHS bytes. The timing sweep charges
0, 2, or 6 extra service ticks per selected descriptor in a serial FIFO.
The archived observation times and format masks remain fixed.

The finite replay rounds the prepared activations to BF16, applies
power-of-two INT8 scaling in the selected groups, and uses an FP32 model
for subissue and spatial receiving boundaries. It checks maximum spatial
absolute error normalized by the reference tile peak with a minimum
denominator of one. Across the compact masks the worst error is 0.1272%
for im2col and 0.3169% for Winograd. All pass the common 1/64 tolerance.
This checks local convolution output for the captured tiles.

## Exact bounds

For ordered matrix completions (m_j), (j=1,ldots,J), with return
service (R) and epilogue service (V), the final spatial-output deadline
(H) is equivalent to the following matrix deadlines:
(m_j le H-R-V-(J-j)max(R,V)).
This is the max-plus expansion of the two downstream FIFO recurrences.
The exact search tracks preparation starts, publications in flight, matrix
completions, and remaining issue service. Starting a ready matrix issue
immediately is optimal given the publication times. It completes no later
and releases its operand storage no later. This requires the fixed order
and allocation rules of the model.

For a proposed earlier spatial-output deadline, propagate its latest
publications backwards through matrix service and the periodic feeder.
Let (L_{i_k}) be that latest publication for selected descriptor (k)
and (g_j) be the release of descriptor (j). Equal integer descriptor
service (c) must satisfy (g_j+(k-j+1)c le L_{i_k}) for all (jle k).
With the raw releases feasible and without byte caps or additional latest
publications, these inequalities are sufficient as well. This follows by
expanding the descriptor FIFO recurrence. The bound is necessary with a
byte cap or tighter publication windows. It gives one extra tick per
descriptor as the maximum for a strict finish improvement on all six
replayed profiles. The solver was cross-checked against 66,196 exhaustive
short schedules.

## Results

The table gives earliest final spatial output at a 12 KiB shared
raw/prepared cap. Each row keeps the same captured tiles and read schedule.
The two coallocated rows use identical LTX-128/9 activations and the same
positive synthetic filter family, so they give the paired comparison between
lowerings. The fixed and cache-fixed rows use LTX-128/9 for im2col and
LTX-256/9 for Winograd. The three timed cases are 0, 2 and 6 extra ticks
per selected descriptor.

| Lowering and read schedule | Wide reference | Compact, 0 | Compact, 2 | Compact, 6 |
| --- | ---: | ---: | ---: | ---: |
| im2col, fixed or cache-fixed | 217 | 215 | 217 | 310 |
| im2col, coallocated | 217 | 215 | 217 | 338 |
| Winograd, fixed or cache-fixed | 188 | 186 | 189 | 281 |
| Winograd, coallocated | 188 | 186 | 189 | 275 |

The compact modes reduce the LHS traffic and array issue counts by 25–30%
on the three im2col profiles and 39–41% on the three Winograd profiles.
At zero extra descriptor service the compact route finishes two ticks
earlier for either lowering. Packing alone yields the same earliest finish
as the gated wide control at this cap across all tested service rates.
At 10 KiB, packing already restores feasibility within the tested horizon
for zero-charge Winograd. Shortening issue service then advances the output
by two additional ticks. At two ticks of descriptor service, all compact
Winograd profiles miss the tested horizon at 10 KiB while wide Winograd
remains feasible. This illustrates how the same mask can reduce LHS traffic
and increase the required shared capacity at a specified deadline.

## When the paired Winograd advantage disappears

For the matched coallocated compact replay with zero extra descriptor
service, the im2col array completes its two tiles at ticks 138 and 203.
Winograd completes them at ticks 106 and 138. The final spatial outputs
are ready at 215 and 186 respectively.

Hold these matrix milestones fixed and let `r` and `v` be additional
nonnegative ticks of Winograd return and inverse-transform service per
tile. The two-tile pipeline finishes at

```text
186 + r + v + max(r, v - 16).
```

The first two increments extend the last tile's own path. The maximum term
is queued work from the first tile. The nominal return already uses all 32
ticks between the two matrix completions. A longer return therefore costs
two ticks of final latency per additional tick of service when the inverse
rate is fixed. With return held fixed, the inverse transform has 16 ticks
of headroom before this queue effect begins.

The replayed Winograd schedule stays ahead of im2col if
`r + v + max(r, v - 16) < 29`. With only the return slower, 14 additional
ticks retain the lead and 15 reverse it. With only the inverse transform
slower, the corresponding values are 22 and 23 ticks. This comparison
conditions on the recorded matrix milestones and independent stage storage.
It leaves the bank schedule, forward transform, and output-buffer
backpressure fixed. A change to any of these requires a new joint schedule.

The issue counts and the byte frontiers can be used as inputs to a cost
model with measured per-stage coefficients. An energy comparison needs
those coefficients for reads, writes, metadata, transforms and the array.
The results are modeled ticks, transferred LHS bytes and shared buffer
capacity for a finite input trace.

The [archive index](index.json) binds the two hosted logs and the evidence
capsule. The [successful replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49908515108)
uses common publication windows closed under the feeder's FIFO spacing.
The first run stopped because its proposed latest publication windows
allowed less spacing than required by that feeder.
