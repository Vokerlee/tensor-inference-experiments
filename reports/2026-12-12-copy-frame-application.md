# Most archived rows trigger the two-copy INT4 exclusion diagnostic

Applying the prepared spectral floor to every captured source row of the
selected expansion gives a stronger diagnostic than the earlier small-bank
comparison. With checkpoint weights,240 of256 rows satisfy the sufficient
two-copy exclusion inequality; with the shared-POT W8 reference,242 do.
Under either reference, all256 satisfy its one-copy inequality.

These are exact comparisons of stored source-SSE and FP64 spectral constants.
The constants and original distance reductions are numerical diagnostics,
so these counts are not independently certified real-arithmetic exclusions.
No neural accuracy or target-energy saving was measured.

[Hosted run 48973452303](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48973452303)
passed three exact-boundary tests and independent replay of all1024 comparison
signs. Source `f1a6e89a983a2de0d958ef34d38c7ba15a8f738b` is tagged
`research/copy-frame-application-source-20261212`.

## Comparison and result

The [prepared floor](2026-12-12-copy-frame-floor.md) concerns fixed receiving
weights W and six contiguous N128 output panels. Every panel may choose one
of at most C representations on the SAME fixed INT4 source grid. Let A_C be
the minimum sum of group lower eigenvalues over all such panel partitions,
and B the largest complete-operator eigenvalue. Let d4 be the nearest INT4
source distance and d8 the error norm of ordinary INT8 source rounding.
The strict condition A_C*d4^2 > B*d8^2 excludes matching INT8 receiving SSE
for every C-copy INT4 construction under those mathematical assumptions.

| Weight reference | One-copy diagnostic | Two-copy diagnostic | Rows not excluded with two copies |
|---|---:|---:|---:|
| Checkpoint | 256/256 | 240/256 | 16 |
| Shared POT W8 | 256/256 | 242/256 | 14 |

A row outside the sufficient exclusion region is not proof that a matching
code exists or can be generated cheaply. Conversely, an exclusion here is
conditional on this fixed-grid, fixed-receiver, receiving-SSE objective.
It does not exclude other grids, alternative final-task accuracy contracts or downstream
cancellation. Copy generation, routing and residency remain paid.

## Inputs and exact replay

Only the two nearest-rounding `source_group_sse` arrays for archived operator01,
`stages.1.blocks.0.mlp.fc1`, from the corrected24November campaign were used.
All256 rows and all six G32 source groups are included. Summing source SSEs
across input coordinates gives the full source squared distance; isolated
receiving-group SSEs were not used. Original source/code words are absent,
so this does not freshly verify the quantizer or bitwise reconstruction.
The nearest-distance interpretation follows the preserved producer's fixed
power-of-two grid and scalar-nearest contract.

The previous spectral capsule supplies the SAME stored A1,A2,B constants.
The operator references differ from the old receiving matrix; the present
inequality uses only old source distances and the explicitly declared new
fixed W. Old receiving SSEs are not transferred to the new reference, and
no new multiplication was performed. An identical affine bias cancels in
same-operator output differences.

The producer converts each stored group SSE to an exact rational, sums all
six groups and multiplies by the fixed stored constants. The independent
auditor decodes NPY binary64 words through stdlib ZIP/struct, converts them
to integer dyadic units and compares integer cross-products. Every reduced
source sum, signed margin and decision is retained. The tests cover equality,
a one-ULP strict-boundary change, zero high-distance cases and a source sum
whose low term would disappear under ordinary binary64 addition.

There was no new model, parameter read, activation, receiving GEMM, calibration
or RNG. Only the existing owning NumPy/test package pins were installed on a
standard hosted CPU runner, with no cache or artifact upload. Producer/auditor
peak RSS was45264/42344KiB;0.46/0.08 seconds document hosted resources only.

## Research consequence

For most rows of this one expansion, the mathematical two-copy grid floor
already obstructs the strict objective of matching ordinary INT8 receiving
SSE. Thus the previous failure is not adequately explained by a weak global
candidate bank alone. A new code constructor needs a changed grid/action
budget, a justified receiving-quality objective, or a more promising operator
regime before further implementation is worthwhile.

The useful methodological distinction is between insufficient observations,
insufficient representation capacity, and an unnecessarily strict local
objective. This experiment diagnoses the second under one declared objective;
it does not establish a new general controller or select the dissertation
contribution. Final-output propagation and practical observation/action costs
remain central research questions.

[Complete row comparisons, audit and reconstructible log](statistics/2026-12-12-copy-frame-application/README.md).
