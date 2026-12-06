# A current-range gate reduces correction work but hides layer regressions

Sixteen global combinations of range gain and sparse-carry budget were executed
on all 48 frozen SANA DC-AE operators. A range-gain threshold of 1.5 removes about
20% of sparse correction steps relative to the ungated coupled policy, but its
worst layer errors grow by 12.35% and 19.68% relative to the earlier adaptive
A9/S8 policy. Near-identical pooled error therefore does not justify this
controller as a safe substitute. Offset and encoding obligations also remain.

## Causal selection rule and arithmetic

The coarse representation is the established current-range zero-point8 control;
the fine representation is symmetric A9, with integer codes in [-255, 255]. Both
use the original post-F2 FP32 source and the same prepared W8 weights. For each
plane/row/K256 group, refinement is eligible when its containing FP32 coarse
step is at least `gain * fine_step`, with the multiplication rounded to FP32.
It is accepted only when the fine code has between one and `threshold` nonzero
balanced-radix256 HIGH entries. Otherwise the row keeps zero-point8.

The global gains are 1, 1.25, 1.5 and 1.75; the degree limits are 1, 2, 4 and 8.
No per-layer calibration, future outputs or additional receiving matrix product
selects a mode. The gate is a resolution proxy, not an output-error certificate.

One signed-I8 LOW matrix pass is followed by sparse HIGH corrections and, for
coarse rows, the zero-point offset times a prepared weight-column sum. These
integer terms combine before FP32 conversion and source/W8 scaling. Ordered K
accumulation, inverse transform and bias match the earlier controls. A separate
direct integer oracle checks the declared product. This arithmetic contract
proposes integrated integer correction; it does not establish an existing ISA.

## Actual output errors and unfavorable cases

Each input supplies 24 operators and 16 sampled spatial windows per operator.
The four historical controls are actually replayed, including all group and
final-output identities. Relative L2 pools squared output errors and reference
energies within one input; it is neither task accuracy nor a layer guarantee.

| Policy | Relative L2, input 0 / input 1 | Worst layer ratio to earlier A9/S8, input 0 / input 1 |
|---|---:|---:|
| Symmetric A8 | 0.01839032 / 0.01736642 | 1.6971 / 1.6440 |
| Full symmetric A9 | 0.01405913 / 0.01345000 | 0.9951 / 0.9945 |
| Earlier adaptive A9/S8 | 0.01416474 / 0.01387586 | 1 / 1 |
| Zero-point8 | 0.01625852 / 0.01559745 | 1.2851 / 1.2415 |
| Coupled S8, gain 1 | 0.01414397 / 0.01377625 | 1.00061 / 1.00769 |
| Coupled S8, gain 1.25 | 0.01414836 / 0.01378244 | 1.05477 / 1.07274 |
| Coupled S8, gain 1.5 | 0.01423009 / 0.01387734 | 1.12350 / 1.19684 |
| Coupled S8, gain 1.75 | 0.01624504 / 0.01557896 | 1.21198 / 1.21948 |
| Coupled S4, gain 1.5 | 0.01623611 / 0.01558951 | 1.17043 / 1.22457 |

S8/gain 1 improves every operator over zero-point8, but improves only 23/22
over the earlier adaptive policy. Raising the gain to 1.25 leaves a favorable
aggregate while increasing the worst layer error by 5.48%/7.27%. Gain 1.5
improves only 7/8 layers over that adaptive policy. Gain 1.75 loses most of the
aggregate advantage over zero-point8. S4/gain 1.5 is also weak: two input-1
operators become slightly worse than zero-point8. All sixteen variants,
including these cases, remain in the evidence.

## Sparse, offset and frontend costs must stay separate

Every coupled variant issues 110,912 LOW matrix vectors per input and no HIGH
matrix vectors. The following counts are logical work, not target cycles.

| S8 gain | Padded sparse vector steps, input 0 / input 1 | Coarse offset vectors, input 0 / input 1 |
|---|---:|---:|
| 1 | 258338 / 265343 | 50809 / 49470 |
| 1.25 | 244763 / 251487 | 55419 / 54466 |
| 1.5 | 208439 / 210723 | 69453 / 69378 |
| 1.75 | 93187 / 94406 | 93196 / 93128 |

Gain 1.25 saves only about 5.3%/5.2% of the sparse steps. Gain 1.5 saves
19.3%/20.6%, while increasing the offset work. Each sparse step reads a padded
128-byte RHS row in the uncached route; offsets instead use prepared column
sums. A strong once-per-context sum-read control requires 435,968/435,456 bytes
at gain 1 and 443,648 bytes per input at gain 1.5. Sparse additions and offset
multiplications are different operations and cannot simply be summed as energy.

The reference materializes both encoders. A projected lazy frontend observes
the range, tries fine encoding only for eligible rows, retains its LOW trial,
and re-encodes rejected trials as coarse. At gain 1.5/S8, this entails
11,350,784/11,257,184 total encoding visits, including
3,896,064/3,802,464 extra visits from failed fine trials. Those visits and their
storage traffic are not an implemented streaming encoder. Reducing the degree
limit to S4 increases the extra visits to 5,357,120/5,281,696.

Declared logical metadata stores six header bytes per source row and two bytes
per selected HIGH entry. The source/trial/packet storage bound, metadata bytes
and conditional visits are checked separately; physical alignment, metadata
ports, queue service, signed/unsigned datapaths and zero gating still need
explicit implementation comparisons. No hardware-energy improvement follows
from this ledger or the CPU execution time.

## Independent reconstruction and reproduction

The [complete evidence capsule](statistics/2026-12-06-range-carry-precision/index.json)
preserves both reports, all 48 compact numerical containers, both logs,
reproduction commands and the complete aggregate table. It contains neither
model checkpoints nor copies of source operands or full outputs. Saved arrays
include source grids, fine carry degrees, gain/selection masks and per-region
errors for every policy, including all four controls.

The independent auditor imports neither the new selector nor its mixed
sparse/offset executor. It reconstructs zero points row by row, recomputes mode
decisions, and uses a binary64 direct dot as an exact integer oracle. It checks
286,261,248 source values, 566,231,040 integer output values and 72,351,744 final
values across the 768 coupled cases, plus metadata, conditional work and
historical-control bindings. All 48 affected tests pass. Shared old source,
weight and inverse conventions are explicitly bound, rather than presented as
independent implementations of every part of the experiment.

The two inputs are development observations. The experiment neither evaluates
a changed complete network nor establishes generalization. Its useful result
is a concrete failure of this scalar range-gain filter under stronger layer
and cost controls, together with reproducible data for subsequent mechanisms.
