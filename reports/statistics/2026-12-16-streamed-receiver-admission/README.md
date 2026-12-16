# Streaming receiver admission for convolution and GEMM

The [preview service experiment](../2026-12-16-conv-preview-service)
found that reading all four tiles before choosing an action
eliminated most of the modeled improvement. This replay moves
the decision to each tile's common raw-ready boundary. It
keeps the matched hardware implicit im2col / Winograd menus
and the additive and signed vector receivers. It also checks
a standalone GEMM fixture with four rows of 256 BF16 activation
values from the four interior positions of each archived
source patch. The center tap of the declared synthetic filters
forms its fixed weights. This fixture uses real captured
activation values with a constructed linear operator. It
does not claim to be a captured GEMM layer of SANA or LTX.

The producer model uses K128 wide issues or K256 narrow issues.
The standalone GEMM keeps four active outputs in the declared
128-lane return and emits an FP32 vector at the end of each
row's K reduction. Each GEMM input row may use the wide
reference or an INT8 rounded representation. The fixed menu
allows prefixes of rows ordered by their local residual bounds.
The convolution uses its earlier archived partial-prefix menu.
The model charges 16 raw-read slots for the convolution patch
and 2 for the standalone four-row GEMM patch. Both use the same
two modeled input slots and refined output lifetimes. No actual
target timing or energy coefficients were used.

Each observed tile supplies a coarse reference interval and
signed post-ReLU error intervals. For the additive readout,
the sum of lower nonnegative branch outputs gives a progressively
available lower bound on the final reference magnitude, with
a common positive floor. For the signed readout, the policy
uses only the floor because unseen branches can cancel.
The policy carries signed error intervals and admits a prefix
only if the resulting maximum coordinate error is at most
1/64 of the current conservative scale. The terminal ReLU
cannot amplify this absolute error. An offline control supplies
the exact final scale without supplying future error intervals.

The time reserve is the best completion with the known all-wide
suffix from the current service state. Before charging the
current observation, check that an all-wide continuation is
still possible by this time even when the observation is paid.
If it is impossible, take a wide action without observing.
After observation, require a certified numerical prefix and an
all-wide continuation no later than the previous reserve. The
wide suffix costs and shape classes are known, and its future
numerical data and observations are not needed. This is a
guard against regressing relative to the no-observation wide
baseline in the declared service model.

## Results

Each row contains 32 timing settings. Entries give the number
of strictly faster cases than a wide no-observation execution.

| Producer and receiver | Free observation | 2 slots when observed | 8 slots when observed | Supplied exact final scale, free observation |
| --- | ---: | ---: | ---: | ---: |
| Convolution, sum | 8 | 8 | 8 | 22 |
| Convolution, contrast | 0 | 0 | 0 | 0 |
| Standalone GEMM, sum | 16 | 16 | 16 | 18 |
| Standalone GEMM, contrast | 14 | 14 | 13 | 16 |

There were no slower cases. At the eight-slot price the rule
admits 96 of 128 observations per convolution receiver, 88
for additive GEMM and 92 for contrast GEMM. Admission of an
observation is distinct from exploiting it. The convolution
contrast receives some observations but still chooses only
wide actions, even when the exact final scale is supplied.

A positive SANA/16 convolution case finishes in 346 model
slots on the wide baseline and 258 with the priced policy.
It skips the first observation, then uses a wide Winograd
tile, a narrowed Winograd tile, a narrowed im2col tile and
a narrowed Winograd tile in order. The completion reserve
after each tile is 346, 314, 290 and 258. A positive LTX-128/9
GEMM sum case gives 69 to 53 slots by observing and narrowing
the second and fourth tiles. These are service-model timings
and declared error contracts, with observation turnaround
modeled as a delay at raw readiness. Actual statistics
circuits, policy evaluation service and the terminal join
are outside these timings.

The independent checker reconstructs convolution residuals in
original coordinates and standalone GEMM rounding directly,
replays the deadline reserve using a separate dependency
graph, and checks the realized final error on every policy
trace. It verified 2,048 tile decisions and 4,946 candidate
time projections. The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49757920153)
and [archive index](index.json) preserve the complete replay.
