# Numerical restriction and grouping stability: exact values with different traffic

The frozen finite-format/source protocol passed eight tests and an independent
audit. It confirms both a restricted grouping-phase effect and the stronger
controls that remove it. Exact reconstructed values and final outputs do not by
themselves establish equal packet counts. Conversely, a full-only packet example
cannot justify a general limitation when internal underfilling is available.

Canonical source: `92483137eccf529404a756f8b09c52ad85a12c14`, tag
`research/native-grouping-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49066756563).
[Full tables, traces and provenance](statistics/2026-12-13-native-grouping/README.md).

## Numerical contract and complete finite scope

The proposed integer format has codes -7..7 and a power-of-two scale rounded
upward to cover the source maximum. Zero blocks use scale one. BF16 inputs and
FP32 accumulation use nearest-even on the explicitly admitted normal finite
domain. FP8 source values are zero, one and 64, exactly representable in E4M3FN;
the auditor checks them with its finite codebook. Proposed INT4 uses a safe
32-bit integer accumulator, followed by FP32 conversion and scale multiplication.
It is not a native capability already declared for the target device.

| Check | Complete prescribed scope |
|---|---|
| Restriction source table | 7,380 nonempty ordered tuples of length 1..4 over the nine fixed BF16 dyadics |
| Contiguous restriction | 70,236 parent/subwindow pairs, 138,843 retained-coordinate comparisons |
| Source-derived grouping | Every m=1..32, eight full eligibility fields and twelve plans per size |
| Issued plans | 384 plans, 9,392 packets with checked source/kernel bindings |
| Native packet traces | Ten distinct ordered kernels, 3,328 accumulator steps |
| Evidence corruption | Four expected independent-audit rejections |

The restriction alphabet is (-7, -6, -1, -1/2, 0, 1/2, 1, 6, 7). All table
sources, scale divisions, reconstructed values and coordinate errors are checked
for exact FP32 representation. Every retained absolute error is nonincreasing
under the declared covering binary-scale rule in this domain. The full general
nested-grid proof remains a HAND mathematical argument, not an executed theorem.

The independent auditor imports neither producer, helper nor existing rational
oracle. It enumerates the fifteen integer codes and an explicit covering-scale
list; it checks native FP32 rounding with stored bit words and exact distances
to neighboring representable numbers. That method is audited on the visited
frozen ranges, not asserted to handle every exceptional or boundary FP32 value.

## Two failure mechanisms and an inherited-scale control

With ordinary unclipped absmax scale amax/7, the parent (7,6,1) is exact, while
its tail (6,1) loses exactness. The ideal rational child scale 6/7 and the actual
stored FP32 scale are retained separately. The complete native division,
nearest-code and reconstruction graph passes the independent bit audit; a common
absolute tolerance 1/8 accepts the parent and rejects the child. Thus a smaller
step without clipping is insufficient to establish the required grid nesting.

Keeping the parent's scale one makes the tail exact. This existing strong
control prevents treating mandatory fresh rescaling as a fundamental obstacle.
Its encoded header, source lifetime, packing and receiving semantics remain paid.

A relative criterion has a different failure. The parent (7,7,1/2) and tail
(7,1/2) both use scale one and have squared error norm 1/4. Their squared input
norms are 393/4 and 197/4. A common relative tolerance 1/16 accepts the parent
and rejects the tail. The native squared-norm comparison uses no square root
or error-denominator epsilon. Inheritance cannot resolve this case because the
retained errors and scales already agree. Exact zero padding changes neither norm.

## A source-derived grouping family

One logical unit contains 128 identical BF16 scalars. Unit zero is 64; subsequent
units alternate between four units of ones and four units of 64s. There are
N=4m+1 units. All receiving weights are one in 128 explicitly identical columns.
This is a promised structured source, not a trained-network workload.

BF16 covers one unit per 256-byte LHS vector and FP8 two. A proposed INT4 mode
would cover four. An observer starts at 64 or 64.5 and replaces its state with
the current unit's exact maximum at EVERY logical unit, including starts skipped
by a physical packet. Its states agree after the first unit. The larger initial
state conservatively withholds the first FP8 option; subsequent full-only fields
agree. This is a declared initial-history difference, not erroneous rounding of
an exact maximum of 64.

INT4 eligibility is computed from actual reconstructed values with maximum
absolute error at most 1/4. Homogeneous windows reconstruct exactly; a mixed
one/64 window fails. Eligible full four-unit windows have eligible two-unit
subwindows, so this family includes a nested safety control. The options are
derived from the source rather than assigned directly by index congruence.

| Policy/interface contract | Initial observer 64 | Initial observer 64.5 |
|---|---|---|
| Full-only longest greedy | 2m+1 packets | m+1 packets |
| Full-only full-lookahead optimum | m+1 | m+1 |
| Full-only extra-unit lookahead | m+1 | m+1 |
| Internal zero-filled underfilling | m+1 | m+1 |
| Full-only four-unit starts aligned to 0 modulo four | 2m+1 | 2m+1 |
| Also require two-unit starts even | 2m+1 | 2m+2 |

Every row is checked at all 32 prescribed sizes. The lookahead rule takes a
monomer if a full four-unit option is absent here but available at the next
start. It needs five source units rather than four and is not claimed generally
optimal. The full-lookahead planner has stronger information access. Internal
underfilling can instead issue three valid units with one zero unit, joining the
previously shifted packet boundaries. These controls remove the linear count
gap on this family. Actual hardware alignment and packing costs are unspecified;
both alignment rows are explicit hypothetical contracts.

All issued packets in every plan reconstruct the valid source exactly. Native
scalar partials and every FP32 vector-add recombination are retained and agree
with the exact positive integer dot product. The common upper bound is
1,056,768, below 2^24, supporting the stated FP32 exactness admission. Repeated
columns do not establish independent hard output coordinates or general GEMM
reproducibility. The protocol is a software arithmetic model, not hardware execution.

## Resource meaning and scientific consequence

The named score is 256 LHS array-input bytes per issued packet, including its
unused lanes. It excludes original source reads, RHS staging, outputs, vector
additions, conversion, zero fill, metadata, observation and setup. Five BF16 units
occupy 1,280 bytes per row versus 1,024 for four, without implying a minimum row
count or a throughput estimate. The 2 MiB argument memory is shared by BOTH
operands; the 64 MiB general memory is on-chip. No hidden RHS bandwidth or native
initial-accumulator port is inferred.

The useful distinction is between numerical acceptance, physical grouping and
the actual resource observable. The fixed examples verify that these contracts
cannot be substituted for one another. Existing grid, interval-planning and
scale-inheritance methods are mandatory baselines. This establishes no PhD
novelty, universal superiority of binary scales, network-quality guarantee,
accelerator energy saving or simulator speedup. Further work must price a useful
certificate/representation construction and compare its full access/state costs.

Hosted verification used Python 3.12.16 standard library only. Tests used 0.08
CPU / 0.18 wall seconds and 21,380 KiB maximum RSS; the producer used 5.22 CPU /
5.23 wall seconds and 55,240 KiB; the auditor used 9.26 CPU / 9.27 wall seconds
and 52,408 KiB. These are verification resources. Complete evidence is 126,372
bytes; the full compressed log is 125,647 bytes. No local numerical run, models,
extra dependencies, engine change or submodule-pin update occurred.
