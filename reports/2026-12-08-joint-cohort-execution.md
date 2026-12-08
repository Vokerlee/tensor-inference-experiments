# Executed convolution cohorts under a joint storage contract

The complete cropped decoder now executes cohorts chosen from current operator
geometry and an explicit memory inventory. The row-wise inverse, whole-column
inverse and global packed control receive the same queue and register budgets.
All produce exactly the same activation codes/scales, layer trajectories and
final output words. This connects the earlier capacity projection to actual
operator dispatch; hardware traffic remains a conditional event model.

## Admission and matched controls

`JointColumnContract.plan` uses current channels, output channels and region
count. Binary admission chooses the largest cohort satisfying both arenas,
subject to an explicit software limit of128 regions. No input values, offline
activation calibration, future outputs or decision GEMM choose the cohort.
A region means one common4x4 output area, not the physical array's M dimension.

The comparison fixes2MiB argument and2MiB result arenas, padded source operands,
one RHS slot,32 return packets and four inverse row engines. Physical lane
reservation remains128 even for an N tail. Each engine reserves4,096 bytes of
vertical registers,512 bytes of input registers and64 bytes of control space.
The latter is an explicit reservation, not a synthesized controller minimum.
Global and whole-column controls retain their materialized inverse workspace
in addition to these register reservations: no unsupported alias credit is used.

Source codes/scales/support, prepared-weight slots, raw prefix/dot buffers,
caller output, typed state/update scratch, encoder/receiver reservations,
queue/in-flight registers, descriptors and version metadata remain included.
The CPU oracle materializes transformed arrays; their complete host allocation
is not asserted to fit either hardware arena. Hardware feasibility still needs
an implementation of the assumed blocked producer, banking and ports.

The runtime adapter records its plan before preparing weights and executes all
admitted cohorts and tails. Headers retain those actual plans. An independent
byte calculation checks each plan, its maximality and complete coverage.
The earlier fixed16-region path remains a functional reference, rather than
the principal performance comparator.

## Complete current-activation execution

The same saved128px decoder crop, central4x4 latent and24 ordinary3x3 layers
are used throughout. Two native repetitions match their reference. All four
FP16-state paths match in final output words,24 layer input/output identities,
reported errors and tails. Canonical row fingerprints independently preserve
source codes and scales across changed cohort boundaries. The fresh fixed16
path also matches its historical complete grouped headers.

All paths issue656,880 real array vectors and ordinary fixed128-FP32 returns.
Source/weight pair guards,46 integer operand forms, typed K recurrence, state
initialization, state traffic, conversions and inverse scalar work remain the
same. Only peak residency and cohort-dependent context setup change. No
clipping, retry, extra learned multiplication or offline calibration is added.
PSNR is49.516975dB and maximum absolute output difference is0.076171875 for
all four paths. One crop does not establish semantic/FID/population acceptance.

| FP16 inverse layout | Executed cohorts | Native context requests | Native useful request bytes | Projected padded PE program bytes | Projected useful ARG fetch bytes | Largest R |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 row-wise reference | 591 | 42,144 | 1,081,016,320 | 1,380,974,592 | 1,081,016,320 | 16 |
| Joint-budget global packed | 206 | 17,271 | 460,423,168 | 565,936,128 | 460,423,168 | 49 |
| Joint-budget whole column | 136 | 11,314 | 296,878,080 | 370,737,152 | 296,878,080 | 77 |
| Joint-budget single row | 116 | 10,148 | 267,714,560 | 332,529,664 | 267,714,560 | 92 |

Native requests and their useful payloads are observed dispatch accounting.
PE programming and backing fetches are independently replayed hardware events
from the exact source/support headers, semantic K identities and declared
single-slot policy. They are distinct transfer edges; their byte totals must
not be added without an energy model. Equal numbers for some useful-payload
columns do not turn projected events into chip measurements.

Against the matched whole-column control, single-row storage reduces padded
program bytes10.31%; against global packed,41.24%. These are improvements in
this defined traffic metric, with unchanged quality and array/scalar work.
The much larger reduction against fixed16 demonstrates why it is important to
compare budget-derived controls. It is not evidence that row-wise inversion
alone provides the entire fixed16-to-admitted gain.

## Finite service at actually admitted cohorts

The service profile now accepts a named executed case and requires its queue
size and engine count to match the admission contract. The following three
current header witnesses use four row engines, four arithmetic opportunities,
two dedicated conversion opportunities, four register ports and independent
single state/spatial ports. Source support and actual return streams are kept.
Each column's updates drain before its inverse; columns do not overlap.

| Current call | Regions | K groups | Array returns | Initialization | Updates | Inverse | Strict sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv_in | 1 | 1 | 46 | 36 | 107 | 285 | 428 |
| up_blocks.1.1.conv1 | 92 | 1 | 4,232 | 3,312 | 4,834 | 7,368 | 15,514 |
| up_blocks.4.0.conv | 4 | 4 | 496 | 144 | 794 | 443 | 1,381 |

These are finite schedules in abstract unit-latency service opportunities,
not physical clocks, optimal lower bounds or complete-layer time. Prefix
ownership, versions, locks, queue backpressure, all returns, initialization
and the literal inverse graph are paid. Source encoding/statistics, weight
setup, shared vector/skip users, final bias and retirement are additional.
At the92-region witness, initialization and inverse remain substantial in
this consumer schedule: increased residency does not make postprocessing free.

## Interpretation and reproduction

Known separable/streamed transformations, register reuse and first-principles
admission are controls, not a demonstrated new dynamic quantization algorithm.
The remaining comparison must account for source production, physical ports,
postprocessing, weight setup and whole-model quality. Earlier localF2 still
has fewer projected weight-program bytes and more array vectors; the present
result does not select an overall energy winner.

[Statistics, complete headers and hashes](statistics/2026-12-08-joint-cohort-execution/README.md)
preserve both execution campaigns, independent audit, service and resource
records. The immutable source snapshot is
`snapshot/joint-cohort-execution-source-2026-12-08`.
The decoder entry point is `scripts/probe_cpu_sana_axis_sharing.py` with
`--canonical-source-rows` and case labels `coherent46-rowwise-fp16`,
`coherent46-budget-fp16`, `coherent46-budget-global-fp16` and
`coherent46-budget-column-fp16`. The independent comparison entry point is
`scripts/audit_joint_cohort_execution.py --current ... --controls ... --historical ... --output ...`.
For service, select `--case coherent46-budget-fp16` and
`--contract four-rows-four-arithmetic` in `profile_column_inverse_service.py`.
Recorded commands, source revisions and source hashes are in the payloads.

The scoped regression passes1,350 tests, with two existing dependency warnings.
Historical Git blobs match the recorded executed-source hashes. Jobs use3GiB
hard memory,2.5GiB soft memory, no swap, two CPUs and a live4GiB Windows-host
free-space guard. Peak recorded cgroup memory is2,684,878,848 bytes; some decoder
jobs encounter soft-threshold pressure, with zero hard-limit/OOM events. No
new model, capture or output tensor archive is created. Host runtime is not
simulated hardware runtime.
