# Remaining-operator profiles do not close the useful-query gap

Static weight-only metadata reduces the bound as output panels are computed,
but it does not permit a profitable precision decision on these saved cases.
At the primary 5% tolerance, all six SANA groups fail before the issue-saving
window closes, including the unpaid remaining-operator spectral control.
The first-panel issue index is **1.057971**; querying until the last potentially
profitable prefix and then falling back costs **1.231884**. These are declared
issue indices relative to one high pass, not measured hardware time or energy.

## Executed evidence

[Run 48866066503](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48866066503)
completed successfully at source `55e590b7e10e7cc6308bf031035fe6bfcf748ec6`,
tag `snapshot/remaining-operator-profiles-2026-12-11`. Nine tests passed without
warnings. An independent implementation replayed all **4,018,176 integer Gram
entries**, 66 remaining-profile values, 12,672 prefix decisions and 145,116
resource-counter values. The [183,081-byte capsule](statistics/2026-12-11-remaining-operator-profiles/)
retains all four weight profiles, eight groups, 32 candidates and controls.

The standard hosted CPU runner fetched four bounded weight intervals totaling
20,496,384 bytes. Their identities, complete W8 reconstruction and K256 scales
match the previously retained complete products. No new model execution,
activation capture or random bank was performed. No local numerical job or
parameter download was performed. Only one selected 16-row group of each
original SANA M1024 invocation is observed; other groups are not replicated.

## Bound on the remaining output operator

For fixed weights W[N,K], source X[M,K] and candidate Q[M,K], write D=Q-X.
In the ideal real-product model the complete error is E=D W^T. Let S contain
the queried N128 output panels and U the remaining output coordinates. Both
high and low versions of queried panels are computed and cached. The bound is

`C_S = ||E_S||F^2 + gamma_U ||D||F^2`, with `gamma_U >= ||W_U||2^2`.

The acquired reference energy `L_S=||Y_S||F^2` is a lower bound on complete
reference energy. A positive L_S and `C_S <= epsilon^2 L_S` are sufficient in
this model. Every earlier prefix bound concerns the same complete error, so
the controller can retain their running minimum. This elementary deterministic
argument does not require a statistical selection correction. The complete
operator cap is never divided uniformly among panels.

For G=W W^T, the primary remaining bound is the maximum absolute row sum of
the principal submatrix G[U,U]. Two orders are fixed without activation data:
natural order and greedy removal of the panel minimizing the next such bound,
with index ties. Exact metadata, an upward-rounded FP32 descriptor and an
unpaid numerical spectral control are retained. The spectral eigensolver
output is not asserted to be a rigorous upper certificate.

## Exact metadata and preparation cost

W8 uses common power-of-two scales per K256 block. Rescaling by the smallest
exponent gives integer A with W=2^emin A. The checked bound
`K max|A|^2 < 2^53` makes every binary64 integer product and partial dot sum
exact under the declared IEEE arithmetic. Safe int64 absolute row sums are
checked separately. The independent auditor reconstructs W separately and
computes the entire Gram with int64 matrix multiplication, then replays every
remaining row sum and greedy choice by direct submatrix operations.

This is **offline weight preparation**, not an extra live activation GEMM.
The recorded dense preparation counts are 28,311,552 MACs for the ConvNeXt
weight and 3,822,059,520 for each of the three SANA weights. These costs require
amortization over weight reuse; they are not free runtime work. The primary
descriptor needs `4(P+1)+2P` bytes per order: 16 bytes at P2 and 58 bytes at P9.
Full Gram matrices and parameter payloads are not duplicated in the capsule.
All diagnostic prefix row sums remain available for independent replay.

The FP32 descriptor is rounded upward against the exact rational value; only
normal-or-zero finite descriptors are accepted. This certifies the metadata
under its stated domain, not source-norm reductions, floating gate evaluation
or native high/low receiving kernels. Dynamic right-hand operands cannot reuse
these immutable-weight profiles without their own preparation costs.

## Results and stopping policy

At RNE and 5%, exact and FP32-upward Gershgorin profiles require all nine SANA
panels in both orders. The numerical spectral control needs these counts:

| Saved SANA group | Natural order | Weight-only greedy order |
|---|---:|---:|
|02|9|7|
|03|9|9|
|04|9|9|
|05|8|7|
|06|9|9|
|07|9|9|

Only counts 1 through 4 are potentially profitable under K128/K256 issue
geometry. Thus neither tested order nor this stronger remaining spectral
information closes the gap. This does not exclude arbitrary orderings,
directional observations, probabilistic contracts or different decision units.
It excludes accepting these tested profiles as a working profitable policy.

The causal policy accepts at the **first** admissible profitable prefix, or
falls back after count 4. It does not choose a cheaper later prefix in hindsight.
All six primary SANA cases fall back there, producing issue index 1.231884 in
every profile/order control. ConvNeXt has no profitable positive panel-query
count and switches observation off before work, giving index 1. Full prefix
arrays, four tolerances, all candidates, both denominator controls and all
programming/setup price sensitivities are retained, including unfavorable cases.

## Hardware scope and interpretation

The inherited schedule pays complete K128/K256 padding, common weight-only
panel order, both queried formats, returned FP32 outputs, source/candidate
traffic, programming and tile-setup scenarios. Nested group query prefixes
permit at most two format visits per panel in that declared schedule. Unknown
groups produce programming bounds rather than observed invocation frequencies.
The capacity witness uses 64 MiB on-chip general memory, shared 2 MiB arguments
and 2 MiB results. Actual bank/port feasibility and RHS programming rate remain
unspecified. CPU timings describe the hosted diagnostic only.

Products are homogeneous fixed-W8 linear products without bias. A shared bias
cancels ideal numerator error but changes relative reference energy and finite
kernel behavior. These inherited FP64 products do not establish native kernel
equivalence, outward finite gate arithmetic, full-network quality or energy.

The useful outcome is a boundary on the available information: reducing an
isotropic worst-direction cap on the uncomputed operator still arrives too
late here. Further work needs a different observation or explicit quality
contract, rather than another scalar threshold fitted to these same groups.
The method, cost accounting and negative controls remain reusable research
assets; no novelty or practical speedup is claimed for this classical bound.
