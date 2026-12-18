# Finite carrier placement in a banked LTX Winograd inverse

The experiment uses 105 regions from 20 archived LTX conv1 calls.
The common reference is the archived binary64 spatial convolution
followed by channel RMSNorm. Timestep modulation is outside the cut.
Implicit im2col uses the archived INT8 direct convolution output.
Winograd \(F(2,3)\) uses the archived sixteen completed INT8-product
planes with the declared binary32 horizontal-first inverse and
bias addition. The three uncoded Winograd return cuts are word
identical. Their error relative to the reference also reproduces the
[archived inverse-state replay](../2026-12-17-ltx-inverse-state-schedule).

## Numerical and transfer comparison

Move a fixed-format return codec before the inverse, after its
first axis, or after spatial reconstruction. The payload table
counts scale fields and one N128 tile/panel, with no wire alignment.
The separate schedule rounds each message to a link-service tick.

| Carrier | FP32 bytes | BF16 bytes | INT12 bytes | INT10 bytes | INT8 or E4M3 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Implicit im2col spatial | 2,048 | 1,024 | 776 | 648 | 520 |
| Sixteen Winograd planes | 8,192 | 4,096 | 3,104 | 2,592 | 2,080 |
| Eight half-inverse vectors | 4,096 | 2,048 | 1,552 | 1,296 | 1,040 |
| Four Winograd spatial vectors | 2,048 | 1,024 | 776 | 648 | 520 |

At relative tolerance 1/128 after RMSNorm, the full-precision
carrier admits 102 direct regions and 85 Winograd regions.
INT12 retains 102 direct, 81 plane, 81 half-inverse and 82
spatial Winograd regions. INT10 admits 47, 28, 30 and 31,
respectively. None of the four uniform INT8 or E4M3 carriers
passes in any region at 1/128. In particular sixteen 8-bit
messages with their scale fields already exceed four full
spatial vectors before downstream service enters the comparison.
The cut determines how many values cross the link and how their
errors enter the remaining inverse.

## Banked service and a conditional crossover

Matrix readiness comes from the same aligned split-port bank
model and archived weight order. The schedule models each
completed result at its matrix issue frontier, with configurable
RHS reuse batches, finite records at both sites and a separate
receiver reservation for the completed spatial region. Local
and remote inverse stages, encoding, decoding and the link are
explicit priced resources. The bit rates, execution costs and
memory budgets are scenario assumptions.

At one tick per matrix issue, unit prep pitch, 128 B/tick
return and 16 KiB available at each result site, the retrospective
1/128 service comparison chooses half-inverse BF16 in 56 of
105 regions and half-inverse FP32 in another two. It chooses
spatial BF16 in 22, direct BF16 in 22, and has no eligible
candidate in three. Increasing the result pool to 36 KiB
changes the half-inverse count to 25 and the local spatial
count to 60. At 2 MiB the local spatial cut wins all 85
Winograd-eligible region comparisons. These are counts within
the fixed tested option and issue-order menu. An earlier
completion does not imply a lower energy cost. Accuracy admission
here uses the measured region errors after the fact.

## A carrier-only certificate and its live-state price

For a fixed spatial position, certify the additional error of
each channel panel relative to its uncoded finite route.
Panel errors compose in squared norm because the channels are
disjoint. If each added error is at most \(1/(k+1)\) of the
uncoded panel norm, then after RMSNorm the extra relative error
is at most \(1/k\). The proof applies unit-vector normalization
to the augmented vector that includes the regularizer. This
criterion leaves the underlying convolution's error relative
to the binary64 reference as a separate term.

The certificate computes signed support for that position
through the remaining inverse. It uses carrier residual norms
plus a finite-rounding allowance to bound its added error.
Independent norms, or projected group sums on sixteen-channel
groups, give a lower norm of the uncoded panel. The projection
only summarizes the same output directions of the declared
finite graph. A favorable control supplies the uncoded panel
and the actual added perturbation. No second GEMM is used.

On the first region of each of the 20 calls, the norm certificate
at 1/128 chooses INT10 on 452 of 600 half-inverse panels, INT12
on 144, and FP32 on four. The aggregate half-inverse payload
is 825,664 B versus 2,457,600 B for that cut's uncoded returns.
At the spatial cut it is 394,816 B. The local certificate
guarantees incremental carrier error on the chosen finite route.
Across the full chain relative to the binary64 reference,
the adaptive half-inverse choice meets 1/128 in 12 of these
20 regions. This distinction also applies to the direct and
other Winograd carriers.

A guard that waits for the full plane cut cannot use the same
state reservation as eager streaming. In a plane-major batch
of eight tiles, before the first tile gets its last plane,
all eight can be holding fifteen completed vectors each.
That is 61,440 B of FP32 state, before receiving the last vector
or charging other working storage. This bound applies to the
declared complete-cut observation and no early release.

The modeled complete-cut observer charges three passes per
carrier vector. It holds eleven producer vectors for the
half-inverse placement, including the eight carriers and
first-axis working state, and nine for the spatial placement.
For LTX call 1 at 36 KiB, 128 B/tick, unit prep pitch and one
tick per issue, the following options meet the measured
full-chain 1/128 tolerance on its captured region.

| Placement and decision | Chosen batch size | Return B | Prepared RHS B | Completion after RMSNorm |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col, FP32 | 8 | 131,072 | 28,753,920 | 40,112 |
| Half-inverse, fixed INT12 | 8 | 99,328 | 51,118,080 | 29,198 |
| Spatial Winograd, fixed INT12 | 8 | 49,664 | 51,118,080 | 29,478 |
| Half-inverse, guarded | 4 | 84,736 | 102,236,160 | 43,360 |
| Spatial Winograd, guarded | 8 | 41,472 | 51,118,080 | 30,144 |

The extra half-inverse observation state eliminates the
eight-tile batch and doubles the prepared RHS traffic. The
smaller return payload does not recover the lost weight reuse
in that profile. Increasing the pool to 64 KiB restores
eight-tile reuse for the guarded half-inverse path. The guarded
small-panel policy and the fixed streaming formats are different
schedules. The comparison does not imply that every early
observer must wait for the full cut. At 1/128 the additional
sixteen-channel sums reduce full-plane payload on the sampled
regions, but select identical formats to norms alone for the
half-inverse cut. Their collection and transport should be
priced before deployment.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50210038343)
checks 676 basis, rounding and service controls. It evaluates
105 captured regions, 48 fixed service profiles across the
archived shape pairs, and 960 adaptive service configurations on
the first region of each call. Successful runs reproduce common
outputs and the default codec decisions. The initial workflow
revision failed to start due to placement of sparse-capture
paths in its configuration. The [archive](index.json) binds
89 source and input objects and the hosted receipts. The
experiment does not measure circuit timing, energy, or final
video quality. It treats INT10 and INT12 as packed return
carriers with two bytes of scale, before any device-specific
alignment and implementation constraints.
