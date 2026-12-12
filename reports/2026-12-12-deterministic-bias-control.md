# Corrected nearest rounding is a necessary stronger control

Applying the complete interval correction to deterministic nearest rounding
preserves its local squared-error guarantee **pointwise**, without random draws.
It also has lower summed error than the corrected stochastic method in every
named finite domain. This changes which control should lead further work;
stochastic rounding should not be preferred merely because its own error can
be reduced. No neural or energy advantage is established by these fixtures.

## Executed and independently replayed

[Run48913288444](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48913288444)
passed six tests at`fa8371f869043d61a4eedd7d0c8e834ee3708c71`, including the
original four stochastic/harmful-control anchors. The independent auditor
checked all11,913 deterministic outputs and pointwise gain inequalities,
complete unchanged domain coverage and every paired summary against the
immutable stochastic parent. It imports no producer or correction-module code.

[Complete evidence](statistics/2026-12-12-deterministic-bias-control/) retains
all rational deterministic records, shifts/intervals/errors and metadata,
parent identities, audit/report and the byte-exact reconstructible hosted log.
Capsule230,930 bytes, SHA-256
`34a607bc0518e672f3ca47da77d54f0b07e009f0b647525831b54a2e06efc78f`.
Report SHA-256:
`b298ad8dfdcd30aeeb46518d05ef6539b68a363fbe848cc10c5872cc32fda559`.
The original stochastic records remain in their parent capsule, unchanged.

No numerical attempt failed. No new source grid, model, weight, random bank or
receiving product was needed. Producer4.85s/45,396KiB RSS and auditor4.79s/
43,632KiB are bounded hosted-CPU reproducibility measurements, not chip timing.

## Same interval, a deterministic error law

For x, let Q be its nearest-even integer quantization on the same unit step.
Set beta=Q-x and variance v=0. The complete grouped error interval then contains
the **actual** error of (UQ)(VQ) against (Ux)(Vx), rather than only its expected
error under a stochastic source. Subtract the interval endpoint nearest zero,
or abstain if the interval contains zero. Exact local squared error decreases
by at least the squared correction for every tested input.

No statistical confidence table or RNG is required for this deterministic
variant. The interval/nearest-endpoint argument is established elementary
analysis; this experiment does not claim a new general theorem or quantizer.
Finite coefficient and native epilogue rounding remain separate obligations.

## Complete paired results

All source grids, receiving rows, groupings, steps and original-input references
are identical to the stochastic parent. Fine/coarse overlap is intentional,
and the counts are not estimates of neural prevalence.

| Domain / groups | Cases | Corrected RNE improves RNE | Corrected RNE beats corrected SR | Corrected SR beats corrected RNE |
|---|---:|---:|---:|---:|
|Quarter /1|3969|408|2376|360|
|Quarter /2|3969|2368|2736|0|
|Sixteenth controls /1|1875|72|1241|497|
|Sixteenth controls /2|1875|1760|1743|0|
|Scalar finite bias /1|225|96|84|0|

Remaining paired cases tie. Corrected RNE never worsens its own raw RNE error,
but there is no universal ordering between the two corrected methods with
coarse groups: corrected SR still wins360 quarter cases and497 fine controls.

| Domain / groups | Raw RNE summed MSE | Corrected RNE | Corrected SR |
|---|---:|---:|---:|
|Quarter /1|3555/8|1311/4|8593/8|
|Quarter /2|3555/8|0|2115/2|
|Sixteenth controls /1|8178007/16384|8009369/16384|114008007/131072|
|Sixteenth controls /2|8178007/16384|0|51963/64|
|Scalar finite bias /1|47251/4096|0|71/4|

Singleton metadata exposes every coordinate and can reproduce the exact error;
its zero entries above are **not a cheap runtime result**. Its O(HK) work can
be comparable to a projection. The nontrivial coarse grouping has only two
coordinates in these fixtures, not a256-coordinate hardware group. The modest
fine-grid improvement and frequent abstention must not be extrapolated to a
trained network or a large reduction dimension.

## Work and transfer limits

Because covariance is exactly zero, the deterministic path can algebraically
omit its coefficient family. The proposed scalar implementation would need
4HG U/V coefficients, live means/ranges of x and Q-x, eight G-term weighted
reductions per output and subsequent scalar product/radius/shrink operations.
This is a symbolic reduced path, not an implemented native omission or measured
schedule. Source residual formation, reductions, metadata, ports and buffering
remain paid. The offline Fraction oracle is not a hardware proposal.

The exact local guarantee applies to this pure bilinear comparison. It does
not establish whole-network dominance: changing different components' errors
can change their cancellation at a later consumer. Nonlinear Q/K normalization,
SiLU/GELU gates and finite receiving/epilogue arithmetic need explicit contracts.
No native precision mode, final task score or physical energy is validated.

## Consequence

Keep the stochastic result as a correct local mechanism and a required control,
but lead with the stronger deterministic comparison. Before a model campaign,
further work must establish useful coarse-group information and paid cost at
real reduction widths, or supply a materially different source of information.
Zero-error singleton controls alone do not justify that campaign.
