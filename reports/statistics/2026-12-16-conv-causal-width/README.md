# Causal width guards for matched fused convolution

The input to every path is the same already encoded common-source
INT8 tile from the [matched fusion experiment](../2026-12-16-conv-matched-fusion/README.md).
The downstream output is the horizontal contrast of a valid
3×3 convolution. Fused implicit im2col only gathers those source
codes. Pruned Winograd prepares twelve live transform planes
in an exact integer lattice. Its selector decides whether each
prepared plane fits symmetric INT8 without rerounding.
A plane that does not pass its guard stays wide. Every captured
fallback has an exactly representable BF16 significand and a normal
scaled exponent, checked independently.

The guards differ only in which data are available at the time
they select a format.

- The whole-tile guard combines signed extrema of the four raw
  positions, pooled across channels.
- The raw-32 guard keeps separate extrema by contiguous 32-channel
  group, then combines their four signed intervals.
- The vertical-32 guard combines two intervals of exact vertical
  partials for each group after transform preparation.
- The peak guard uses the exact maximum absolute code of each
  prepared plane.

The raw guards run on a serial observer after raw source acquisition
and in parallel with transform preparation. Both must finish before
the selected widths are used. The vertical and peak guards wait
for preparation in this model. Observer charges use 128 examined
values per model tick and one tick per 16 interval-group descriptors.
A narrow Winograd plane pays a converter-pack job before its issue.
Direct uses the packed incoming INT8 representation under its assumed
feed service and pays no transform observer or narrow-pack job.

The timed sweep uses C160, C192 and C256, where packing a plane into
K256 saves one issue over two K128 chunks. It matches two data
cohorts, two rates, local and external reconstruction, the same
10,240-byte result arena and two lending calendars. The
all-wide Winograd controls bypass observation. Width selection
preserves the declared source code semantics. The experiment
does not certify the original INT8 quantization against a task
tolerance or model a particular accumulator implementation.

## Results

Each channel count contributes 96 live planes from eight captured
tiles. Every narrow decision is lossless at the shared scale.
The remaining cases use the verified wide format. In a separate
constructed witness, an exact peak of 127 has a raw interval
bound of 508 because different channels carry the extremes.
Putting the extremes together yields an actual peak of 507,
which needs more than eight integer significand bits and can
fail both symmetric INT8 and exact BF16 storage.

| Channels | Whole-tile intervals | Raw 32-lane intervals | Vertical 32-lane intervals | Exact prepared peak |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 43 | 43 | 74 | 90 |
| 64 | 34 | 37 | 70 | 89 |
| 96 | 44 | 47 | 82 | 94 |
| 128 | 35 | 38 | 79 | 94 |
| 160 | 34 | 38 | 79 | 94 |
| 192 | 30 | 33 | 78 | 94 |
| 256 | 29 | 32 | 75 | 93 |
| Total | 249 | 268 | 537 | 648 |

The timing ranking is different from the ranking by eligible
narrow planes. At C160 and C192, the central fused direct path
beats the modeled Winograd schedules under all tested guards,
including the exact peak. At C256, the local inverse with exact
peak wins in four settings and loses in four. For the external
inverse with exact peak, two settings favor Winograd, four
favor direct, and two have overlapping bounds.

Positive SANA/4, local inverse, C256 and the FFFFR calendar
illustrate the conversion dependence. Periods are model ticks
per four tiles. Direct with incoming INT8 takes 384 ticks for
both rate profiles.

| Winograd policy | Narrow planes per four tiles | Fast preparation/converter profile | Slow preparation/converter profile |
| --- | ---: | ---: | ---: |
| Wide | 0 | 384 | 388 |
| Whole-tile intervals | 6 | 372–372.5 | 400 |
| Raw 32-lane intervals | 8 | 368–370 | 396 |
| Vertical 32-lane intervals | 36 | 332–333⅓ | 472–473⅓ |
| Exact prepared peak | 47 | 294–296⅔ | 456–460 |

In the slow setting, the tighter guards reduce matrix and
shared-link work but introduce converter and source-credit
dependencies on the certified critical cycle. The exact peak
still proves all the chosen narrow planes are legal. This
distinguishes a lossless-width decision from a profitable
resource decision.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49812158846)
checks 56 captures, every format bound, observation readiness,
132 event graphs, 264 repeating schedules and 149,588 dependency
inequalities. The [archive index](index.json) binds the source
and captured inputs. Observer bandwidths and packing rates are
model parameters. No silicon cycles, energy, or task accuracy
were measured.
