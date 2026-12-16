# Convolution service from the source banks to a vector receiver

This experiment composes the prior [bank read model](../2026-12-16-conv-bank-deadlines)
with an ordered pipeline for packed implicit im2col and spatial F(2,3)
Winograd. Both compute the same valid 3×3 convolution regions. Each
whole 2×2 output tile captures a common 4×4 source patch. The test
includes 6×6 and 8×8 inputs and 64, 128 and 256 input channels. Inputs
are written row-major. Bank layouts and read/write port conditions
change identically for both paths.

## Scope of the service model

Banks with the same write trace and one read per source word deliver
each prefix of source patches at the earliest attainable time, by
prioritizing each word's first tile. We then solve seven ordered
stages for each tile: capture and prepare, send LHS, execute matrix
issues, transfer completed K sums, invert, emit and consume. Across tiles,
each resource executes its phases in ascending order of tile index
plus phase index, breaking ties by phase index. Acyclic precedence and
per-resource ordering give each start as the maximum of its
predecessor finish times and the required source readiness.

The preparation model charges operand packing, and for Winograd 32
separable input additions per group of 32 source channels per tile.
The inverse consumes 24 FP32 vector additions. The external link
shares 256-byte LHS and 512-byte FP32 return service. With an external
inverse, Winograd returns sixteen planes over that link. With a local
inverse they traverse a separately charged internal link at the same
modeled per-vector service cost, and four spatial vectors go over the
external link. The downstream receiver consumes four final vectors
for every path. The matrix engine retains K reductions locally.

A backward bank schedule minimizes source-word retention at the
actual capture times. Operand and FP32 stage reservations are
tracked separately, including full 32-bit capture and intermediate
scratch. All 1,152 schedules fit the modeled separate 2 MiB argument
and result limits. Prepared weights are warm, with four im2col windows
sharing the same panels. Cold loading, cache delivery bandwidth,
physical transform arithmetic, network accuracy and energy are
outside the model. The earliest times are exact for the fixed
phase order and declared resource assumptions. Fitting these
capacity limits establishes a witness under the stated reservations.

## Results

| Fastest to last receiver output | Settings out of 384 |
| --- | ---: |
| Implicit im2col | 116 |
| Winograd with external inverse | 192 |
| Winograd with local inverse | 76 |

Direct wins total time in 52 settings despite issuing more matrix
vectors than either Winograd alternative. In 144 settings direct
delivers the first output tile earlier and loses on the last one.
Moving the inverse local makes Winograd cross from slower than
direct to faster in 28 settings. The opposite occurs in four.
They are outcomes of the chosen service and phase orders.

For example, the 6×6, C64, K128, channel-aligned single-port case
with two matrix slots per issue and input/inverse rates 16 and 8
has a common readiness vector of 52, 60, 68 and 72 slots:

| Path | Matrix issues per tile | First tile at receiver | Last tile at receiver | Peak matrix-local result bytes |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 20 | 144 | 264 | 4,096 |
| Winograd, external inverse | 16 | 167 | 279 | 24,576 |
| Winograd, local inverse | 16 | 167 | 263 | 26,624 |

Holding the bank and matrix conditions fixed while lowering the
input/inverse rates to 4 and 2 gives last-output times 264, 324 and
284. The memory layout and matrix issue counts are identical across
the two rate settings. With K256 and C128 under the slower transform rates and
four matrix slots per issue, the last output arrives at 424, 420 and
428 respectively. Moving the inverse affects both external service
and the dependencies before final transfer.

## Verification

A separate checker reconstructs each prefix readiness from write
releases, replays the source windows, tests selected suffix read
capacity optima, solves the stage predecessor graph and independently
counts peak live storage. It rejects three modified witnesses.

The [successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49712980523)
retains the complete schedule and checker result in the [indexed archive](index.json).
The first attempt exposed duplicate direct weight reservations. The
second calculation and audit passed and produced the same capsule,
but stray shell lines made its archive step return a failure. The
successful run removes those lines.
