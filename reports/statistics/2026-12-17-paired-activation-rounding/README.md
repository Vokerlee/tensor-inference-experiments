# Paired rounding on native activation code grids

The prepared receiving weights define a positive definite source
metric. Each disjoint pair within a physical scaling packet has
unit diagonal entries and a signed off-diagonal coefficient of
magnitude 1/4, 1/2 or 3/4. The compiled multiplier bounds the
operator norm of the receiving map preconditioned by this metric.
Multiplying it by the encoded residual's metric energy gives a
deterministic squared preactivation-error bound. Pairing uses
weight columns and no activation calibration data.

The runtime encoder chooses between nearest rounding and its
adjacent codes on the existing grid. With equal spacing and
equal oriented residual signs it considers a single flip, on the
larger eligible residual. Its test is one shift/add comparison.
An unequal dyadic grid may need a double flip for opposite signs.
The change as a function of one or two signed step sizes needs
only shifts and additions because the steps are powers of two.
The independent bracket enumeration checks each implementation.
The matrix receives the same code format and packet scales.

At uniform step h, the exact worst paired metric energy in a
fully covered two-coordinate cell is h² / (2(1 + rho)), where
rho is the magnitude of the off-diagonal coefficient. The
packet can combine those static coefficients and its single
step. The cover test falls back to the larger nearest-rounding
bound when the source reaches beyond the endpoint grid.
This path needs no measured residual norm. A coefficient can
decrease the covering energy and increase the multiplier, so
the product determines whether the bound improves.

The offline multiplier uses an exactly summed integer Gram for
an auxiliary weight copy, infinity norms of powers 1, 2 and 4,
and an entrywise enclosure for the auxiliary copy's rounding.
Neither offline algebra nor additional matrix products enter
the runtime rounding loop. The early relative RMSNorm check
also requires a reference norm floor. The replay estimates
that floor with one or four explicitly separate reference dot
products, which must be priced if acquired. The late check
uses the actual candidate norm. Forward arithmetic and the
imposed normalization use decoded fixed weights and binary64.

## Matched outcomes

The replay compares 624 format rows over 103 fixed learned
receiving maps. These include the ConvNeXtV2 N128 projection,
paired Wan temporal contrasts and paired SANA fragments.
The strongest matching considers pairs inside eight adjacent
lanes. A separate adjacent-only control has less routing cost.
Winograd and implicit im2col construct different encoded
operands for the same receiving output. RMSNorm in this audit
is a diagnostic readout. The SANA cases have four outputs
from sampled filter contributions.

| Source, relative RMS tolerance | Realized nearest / paired | Late certificate nearest / metric-only / paired | Early with four scalar probes nearest / metric-only / paired |
|---|---:|---:|---:|
| GEMM INT8, 1/32 | 48 / 48 | 7 / 11 / 14 | 7 / 7 / 8 |
| GEMM E4M3FN, 1/32 | 48 / 48 | 5 / 8 / 9 | 3 / 5 / 7 |
| GEMM INT4, 1/16 | 1 / 3 | 0 / 0 / 0 | 0 / 0 / 0 |
| SANA im2col INT8 fragment, 1/32 | 47 / 48 | 1 / 3 / 6 | 1 / 3 / 6 |
| SANA Winograd INT8 fragment, 1/32 | 47 / 48 | 4 / 9 / 13 | 4 / 9 / 14 |
| SANA Winograd E2M1 fragment, 1/16 | 21 / 18 | 0 / 0 / 0 | 0 / 0 / 0 |

Counts use the same 48 rows in each family. Four SANA reference
dot products recover the entire diagnostic fragment. They are
not a cheap full-panel observer. The actual scalar probe count
is paid separately from the rounding comparator. For GEMM INT8
at 1/16, the metadata-only integer cover checked after the
candidate is available certifies 31 nearest and 34 paired rows.
With the paired metric applied to the unchanged nearest codes
that count is 24. A tighter radius for the observed residual
and a tighter bound using only the grid are separate criteria.

Every window-eight row lowers its computed radius upper bound
relative to the plain nearest baseline. Actual error increases
in some rows. On GEMM INT4 the median preactivation squared
error ratio is 0.985, 21 of 48 rows worsen, and the number of
nonzero codes rises by 208 across those rows. On SANA Winograd
E2M1 the median preactivation squared error ratio is 0.575
while the 1/16 normalized pass count falls from 21 to 18.
On the Wan A4 controls, neither tested rounding passes 1/8.
These distinctions matter for graph validation and for combining
rounding with sparsity.

Calibration-based activation rounding already exists in
[AQuant](https://arxiv.org/abs/2208.11945v3), and a coupled weight
rounding objective is central to [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html).
This experiment tests a particular dyadic paired rule and its
covering certificate. It makes no claim to general novelty of
adaptive rounding. Real critical paths, finite native accumulation,
descriptor traffic, task quality and device energy remain open.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50064274745)
checks 59,859 exact grid controls and 624 format rows. Earlier
successful replays match the overlapping calculations. One
intermediate job exposed a coefficient filename error when the
Wan loader was changed to stream its rows within the memory cap.
The [archive index](index.json) retains all frozen inputs and logs.
For a shared encoding used across two output panels, see the
[separate physical reuse control](../2026-12-17-paired-activation-sharing).
