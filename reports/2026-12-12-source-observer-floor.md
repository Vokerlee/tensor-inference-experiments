# Position-free observations can hide different receiving errors

This fixed synthetic check tests a static ambiguity bound against actual
BF16 source words. All five positive-bound receiver families realize the
bound under both declared BF16 rounding modes. Two additional families
retain the zero-bound and inapplicable-rank controls. This validates the
implemented finite construction; it does not establish neural prevalence,
a useful network error threshold, a new general theory or an energy benefit.

## Receiving operation and observation

Let `W` be the fixed `p × n` real receiving matrix and `x` its free source
coordinates. Append an anchor equal to one, with a zero receiving column.
The source quantizer has step `h=1/64`, nearest-even integer rounding and
symmetric signed clamp at 127. All free coordinates lie strictly inside
`(-h/2,h/2)`, so their codes are zero and the anchor code is 64. Consequently
the receiving residual is `-Wx` and its squared Euclidean norm is
`E(x)=||Wx||²`. This quantity measures numerical error, not physical energy.

The paired input permutes the actual free BF16 words. Both sources have
the same complete word multiset, maximum one, quantizer step, and **ordered**
integer codes. Therefore any scalar estimator using only this observation
returns the same estimate on both sources. Its worst absolute error in
estimating `E` is at least half the difference between their receiving
squared errors. Position-sensitive observations are outside this class.

The receiver reference is exact real multiplication of finite rational
operands. Rounding in an emitted matrix kernel is not included. The step
is the declared power-of-two diagnostic quantizer, not an `amax/127` rule.

## Frozen static descriptor and source construction

A weight scan gives `C=||W||F²-||W1||²/n`, where `1` is the all-one vector.
For `1<=p<=n-2`, use the rank upper bound `r=p` and `s=min(2r,n-1)`:

```
D_static² = C² · 2 · (1/r - 1/(n-1)) / s
c = 1/256; epsilon = 1/128; alpha = 16127/16384
L² = c⁴ · alpha² · D_static² / 4
```

`L` is the candidate lower bound on worst scalar estimation error for this
observation class. The replay compares the exact squared observed half-gap
with `L²`; it does not validate an irrational square root numerically.
Descriptor construction needs no Gram matrix or eigensolver. Its exact
fractions are offline reference arithmetic; native preparation, rounding
enclosures and amortization have not been implemented or priced.

For `n<=6`, an offline FP64 eigensolver proposes a permutation and direction.
These are witness proposals, not certified spectral results or a runtime
observer. The `n=255` case uses a prescribed active/zero-column exchange.
Scaled directions are rounded **directly** from retained binary64 values
to BF16, avoiding double rounding through FP32. Both gradual underflow and
RNE followed by subnormal-result flush are checked. The norm condition
`||x||<=c(1+epsilon)` is verified exactly after rounding.

## Complete result

Both rounding modes give the following exact observed half-gap squares.
No matrix, case or control was changed after observing the result.

| Receiver | `n,p` | `C` | Observed half-gap² | Positive floor realized |
|---|---|---|---|---|
| Common columns `(1,1,1)` | 3,1 | 0 | 0 | Zero-floor control |
| Selector `(0,0,2)` | 3,1 | 8/3 | 1/1073741824 | Yes |
| Contrast `(1,-1,0)` | 3,1 | 2 | 12321/70368744177664 | Yes |
| Two coordinate selectors | 4,2 | 3/2 | 1/17179869184 | Yes |
| Identity | 4,4 | 3 | 0 | Rank floor inapplicable |
| Fixed signed three-row matrix | 6,3 | 47/3 | 107275672615609/18889465931478580854784 | Yes |
| `[I128 | 0]` | 255,128 | 32512/255 | 1/17179869184 | Yes |

The last family plus its anchor has 256 source coordinates. It checks
width-scale finite geometry; it is **not** a single BF16 cycle on an array
with 128 BF16 input values per cycle, nor an implemented FP8/BF16 mapping.
The identity correctly has no positive rank-based floor. Neither this
test nor the zero-bound control is removed from the fourteen outcomes.

## Independent checks and remaining question

Hosted [run 48992329143](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48992329143)
passed all nine tests at immutable source
`8b9356fac897ad1966e453ba8d39b10f6a880b9e`. An independent standard-library
auditor reconstructs literal weights, explicitly centers rows, searches
representable BF16 neighbours, and exactly checks all fourteen outcomes
and forty-four codec controls. It imports no producer or NumPy code.
Tests reject altered sources, descriptors, rank applicability, codecs,
permutations, floor flags, receiving errors and missing controls.
The [complete evidence](statistics/2026-12-12-source-observer-floor/README.md)
retains both JSON files, the full job log, source hashes and restoration data.

An ambiguity bound on estimating `E` does not itself rule out a useful
precision-selection policy. A fixed decision budget may admit both inputs;
a conservative policy can also reject both. Further work must specify the
decision contract, admissible source support and paid positional information.
The constructive target is a sufficient observation with justified acquisition
and update costs. Another sweep of these pairs would not answer that question.
