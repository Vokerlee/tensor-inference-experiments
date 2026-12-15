# A specified LayerNorm producer does not remove FP8 statistic ambiguity

Two constructed inputs are unchanged by the BF16-store output of the declared
FP32 LayerNorm model. Both then yield the same ordered E4M3FN codes, source
histogram and residual-square vector, but different full receiving losses.
Thus the earlier ambiguity is not restricted to inputs lacking a normalization
producer. This is a finite semantic counterexample, not an admission-rate or
network-quality result and not a new precision-selection algorithm.

[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49614687791),
job `152793241344`, attempt 1, source
`63fa62de9c92a528f7c663cdf671161efe15e267`.
[Complete original records and log](statistics/2026-12-15-normalized-fp8/index.json).

## Explicit producer and conversion contract

The logical width is 192. Let `b` be +1 on the first 96 coordinates and -1
on the rest. In each half, `v` contains 48 each sign. The source is
`x = b - 2^-7*v`, with equal counts of the four BF16 values
`±127/128` and `±129/128`. Its mean is zero and variance is `1 + 2^-14`.

LayerNorm uses binary32 nearest-even sum, division for the mean, subtraction,
squaring, square summation, division for variance, stabilizer `2^-16`, a
correctly rounded square root, and division before a nearest-even BF16 store.
Gain is one and bias zero. The complete arithmetic trace is retained. The
stored BF16 output equals the original source word for word, although the
intermediate binary32 quotient need not equal it. This is the explicitly
specified producer model; it does not assert identity with every library
implementation, approximate reciprocal square root or target chip.

The 64 zero padding values are appended **after** normalization. Normalizing
the physical 256 entries would be a different computation. Current-range
E4M3FN selects scale `2^-8`; all active codes are `0x78` or `0xf8` according
to `b`, reconstructing `q = b`. The residual is `2^-7*v`, with SSE `3/256`.

The two arrangements use fixed columns 5 and 3 of the previously preserved
frame. Coordinates are sorted separately inside each half; the first 48
receive the negative sign. No new direction, amplitude, model or threshold
search followed the result. The midpoint witness rule and both fixed columns
were specified before implementation.

## What remains indistinguishable

Both cases have the same source histogram, absolute range, energy and mean;
the same producer scalar mean and variance; the same ordered FP8 codes;
zero residual sums in both halves; identical pointwise residual squares;
and the same diagonal-weighted residual energy and global norm interval.
This does not make arbitrary ordered-source or retained intermediate-prefix
observations equal. A controller allowed extra information may distinguish
the inputs.

For the complete N768/K192 saved receiver, exact receiving SSEs are:

| Fixed frame column | Exact receiving SSE |
|---|---|
| 5 | `5796518277215519296355 / 302231454903657293676544` |
| 3 | `33899146332532187871729 / 604462909807314587353088` |

The frozen midpoint rule gives budget
`45492182886963226464439 / 1208925819614629174706176`.
The first FP8 candidate passes that absolute budget and the second fails.
This midpoint establishes a discriminating budget; it is not an externally
given operating threshold or a free calibrated runtime quantity. Reproducing
both exact decisions is a stronger contract than conservatively choosing
a safe higher mode without a query.

## Independent verification and boundaries

The auditor imports none of the new candidate modules. It independently
reconstructs the saved receiver, derives the prescribed patterns from the
immutable frame, checks every arithmetic operation through exact predecessor/
successor midpoint cells, validates all BF16 stores and independently enumerates
the finite FP8 book. Receiving losses agree through both a Gram quadratic
form and direct fine/coarse output differences. All 768 coordinates per
output are retained. All eight prescribed corruptions were rejected.

The five-member evidence archive is 32,772 bytes. Production, audit and controls
used 1.62, 1.84 and 1.86 hosted seconds, with peak RSS 57,140, 48,572 and
47,932 KiB. These are verifier resources, not modeled-device performance.
No numerical research ran locally, and no new model or package was downloaded.

The producer uses deliberately declared unit gain and zero bias. The result
does not establish these exact sources in the saved trained receiver's real
upstream trajectory or their frequency in any network. The matrix is the
same reconstructed INT8/FP32-step W8 bank as before, not its original trained
FP32 tensor or an admitted native FP8 RHS. Receiving arithmetic is decoded
real arithmetic, separate from native accumulation and final neural accuracy.

Keep this result as a producer-domain limit on the listed observations. Any
constructive controller still needs a useful acquisition/cost mechanism and
comparison with global/diagonal, ordered-source, direct-query and no-query
controls. It does not justify another pattern or spectrum sweep by itself.
