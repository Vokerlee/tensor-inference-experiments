# Degree-limited correlation observers: improvement ceiling and acquisition band

For the specified observer class, one selected correlation per coordinate can
improve its squared error bound by **at most about 8–22%** across ten stored
forms. These are uniform upper ceilings, not achieved improvements, error
reductions, safe-admission counts or energy savings. Unlike the preceding
inconclusive scalar-dominance screen, this result restricts how much such an
observer can change a decision and gives a conditional rule for skipping it.

## Class, definitions and bound

Let G be the given symmetric quadratic form, r the realized source residual,
`a_i=sum_{j!=i}|G_ij|`, `D_i=G_ii+a_i`, and
`U0=sum_i D_i*r_i^2`. Assume D_i is nonnegative and a zero D_i has a_i=0.
Choose an undirected edge graph E of maximum degree d. The observer retains
G_ij on selected edges and adds the magnitudes of unobserved coefficients to
its diagonal. Its upper bound U_E satisfies

```text
U0-U_E = sum_selected(i,j) |G_ij|*(r_i-sign(G_ij)*r_j)^2
        <= 2*sum_i T_i(d)*r_i^2 <= Rraw_d*U0,
Rraw_d = max_i 2*T_i(d)/D_i,
R_d = min(1,Rraw_d),    alpha_d = 1-R_d,
max(U_E,0) >= alpha_d*U0.
```

T_i(d) sums the d largest off-diagonal magnitudes in row i; a wholly zero row
contributes zero to the ratio. This follows from `(u-v)^2<=2(u^2+v^2)` and
the degree constraint. It holds for every r and every graph in the class,
including graphs selected using the current residual.

For any unchanged bank of nonnegative upper bounds C_j, define
`B0=min(U0,C_1,...)` and `Bnew=min(max(U_E,0),C_1,...)`.
Then `Bnew>=alpha_d*B0` as well. A strong existing scalar bound therefore
does not invalidate the ceiling. This statement does **not** extend to all
reweighted sparse PSD majorants, nonlinear observers or changed baseline banks.
The elementary quadratic inequalities are classical; no generic new theorem
or hardware implementation is claimed.

## Saved-form results

Only the previous [sparse-correlation screen](2026-12-12-sparse-correlation-screen.md)
is read. There are ten distinct 128x128 stored output Grams / adjoint-domain
forms, with twenty aliases from ConvNeXt V2, SANA and LTX. They are **not** the
original forward input Grams, ten network trials, or twenty independent forms.
The parent's formation rounding remains part of the stored-form contract.

The table gives R_d, rounded for display. Exact fractions for all rows and
all 128 degree budgets remain in the evidence.

| Form | d=1 | d=2 | d=4 | d=8 | d=16 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.2243 | 0.4178 | 0.6383 | 0.7880 | 0.9676 |
| 1 | 0.1291 | 0.2207 | 0.3670 | 0.5856 | 0.8060 |
| 2 | 0.1024 | 0.1599 | 0.2453 | 0.4086 | 0.6489 |
| 3 | 0.1341 | 0.1836 | 0.2938 | 0.4541 | 0.7068 |
| 4 | 0.1785 | 0.2730 | 0.3700 | 0.5002 | 0.7400 |
| 5 | 0.1311 | 0.2305 | 0.3267 | 0.5128 | 0.7759 |
| 6 | 0.0799 | 0.1314 | 0.2192 | 0.3708 | 0.5970 |
| 7 | 0.1207 | 0.1772 | 0.2771 | 0.4325 | 0.6490 |
| 8 | 0.1227 | 0.1988 | 0.2990 | 0.4323 | 0.6387 |
| 9 | 0.1671 | 0.3206 | 0.4378 | 0.5797 | 0.8048 |

At d=32 the bound already clips to one on seven forms; at d=64 it clips on
all ten. A value one is uninformative, not evidence that a complete improvement
can be achieved. Higher degree increases potential information but also the
number of paid pair products, gathering, retention and coefficient traffic.

## Conditional acquisition algorithm

For a configured squared absolute error threshold tau²:

1. If B0<=tau², the existing bounds already permit the coarse result.
2. If alpha_d*B0>tau², no observer in this class can rescue it: skip correlations
   and refine the computation.
3. Otherwise, when `tau²<B0<=tau²/alpha_d` and alpha_d>0, acquire selected
   correlations and decide using Bnew. If alpha_d=0, there is no upper cutoff.

At d=1 the upper band multiplier ranges approximately from 1.087 to 1.289
across these forms. This limits which baseline values could benefit, **not**
how many examples fall in that band. Arbitrarily many inputs may be near a
threshold, so a modest bound improvement can still change many admissions.
Nor does being in the band prove that a suitable graph exists.

This is an unimplemented candidate algorithm. Its useful coarse product should
be retained for digit refinement; a discarded selector GEMM is not free.
Progressive arithmetic and coarse-product reuse are established comparators,
including the existing one-pass progressive guard experiments. An absolute
threshold or a separately justified coarse-output-relative threshold must be
linked to the intended consumer; a local guarantee does not itself control
the final network output.

For a 128-coordinate form, maximum degree d allows at most 64d pair products
per residual vector. This is not a native throughput estimate. The target's
256-byte-per-cycle ingress, coefficient access, nonlocal gathers, residual
buffers, finite counters, result norm, control latency and weight context all
need a schedule and cost model. Current eight-bit hardware uses FP8; an integer
path is a proposed change, not existing support.

## Verification and next gate

[Run 48945203725](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48945203725),
job150539268086, source `e15e8b82fd07c8eb0fd7e8d84e99a3d42b699446`, passed on
the first attempt. Four tests include every graph on four vertices and every
ternary residual, the unchanged strong scalar-bank comparison, zero and invalid
domains, monotonicity and a sharp degree-one matching control. An independent
integer cross-multiplication auditor replayed **163840 exact row ratios and
1280 degree decisions**, without importing the producer or its core.

[Complete statistics](statistics/2026-12-12-sparse-correlation-caps/README.md)
retain every ratio, maximum, remaining factor, prespecified display menu,
alias and source identity, plus the full audit and lossless successful log.
No matrix square, eigenvalue calculation, new model, parameter download,
activation replay or random sampling was performed in this follow-up.
Hosted CPU duration is not target-chip time or energy.

Before a physical implementation, a distinct next gate must establish an
actual observer improvement over the strong bound bank on the intended
forward residual domain and price its admission band. Do not silently use
these output Grams as forward geometry or count this ceiling as achieved
neural benefit. Reweighted majorants are a different class requiring their
own nearest-prior comparison, proofs and cost gate.
