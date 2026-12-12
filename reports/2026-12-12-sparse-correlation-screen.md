# Sparse correlation observers: a capability and an inconclusive exclusion

The first class-wide dominance test excludes no degree budget on the ten
stored quadratic forms. This does not establish that a useful sparse observer
exists. Separately, a constructed dense K256/N128 example shows why signs of
residual correlations can matter even when source histograms and coarse
results are identical. Both outcomes are retained, without interpreting a
passed consistency audit as a practical precision-selection improvement.

## Observer and all-graphs test

For a symmetric form G and source residual r, the target is `r^T G r`.
Choose an undirected observed edge set E with maximum degree at most d.
Set `a_i=sum_{j!=i}|G_ij|` and `t_i=sum_{j:(i,j) in E}|G_ij|`. The observer
matrix H_E has diagonal `G_ii+a_i-t_i`, contains G_ij on observed edges,
and is zero elsewhere. Its quadratic form uses residual squares and the
selected signed products `r_i*r_j`.

The gap has the exact signed-Laplacian representation

```text
r^T(H_E-G)r = sum_{unobserved i<j} |G_ij|*(r_i-sign(G_ij)*r_j)^2 >= 0.
```

This is classical quadratic majorization, not a new general theorem.
Selected correlations, metadata, operand retention, gathering and finite
arithmetic have costs. No additional full receiving GEMM is proposed online.

Let T_i(d) be the sum of the d largest off-diagonal magnitudes in row i.
Gershgorin supplies the graph-independent lower bound
`H_E >= L_d I`, with `L_d=min_i(G_ii+a_i-2*T_i(d))`.
The strong scalar control is `gamma*||r||^2`, where
`gamma=sqrt(B2)` and `B2=||G^2||_infinity`. For symmetric G this is a valid
spectral upper bound. When `L_d>=0` and `L_d^2>=B2`, every such graph is
dominated by the scalar control for every r, including an adaptively chosen
graph. Failure of this sufficient exclusion is not a positive result.

## Stored-form scope and result

Reuse only the immutable receiver-witness capsule. Its twenty records contain
ten byte-distinct 128x128 output Gram matrices, with each repeated twice.
The families are ConvNeXt V2, SANA and LTX. All aliases are retained; they are
not twenty independent matrices or task samples.

These are **output Grams WW^T**, used here as given quadratic forms or
adjoint-domain geometry. They are not the original forward input Grams W^T W.
The exact analyzed form is the symmetric part of the stored binary64 entries.
The parent's formation rounding is not silently removed, and no new original
forward-error or final-network result follows from this analysis.

All ten forms have first degree not excluded equal to zero. Consequently
none of the 1280 degree-budget tests proves the desired all-graphs dominance.
The test can be inconclusive because its minimum-row bound is loose. Do not
call these ten successful observer designs, or tune one graph after this
result and present it as a prespecified improvement.

## Constructed dense BF16 capability control

Let H be the 128x128 Hadamard matrix and use dense weights `W=[H;H]`.
The source coarse value is 3/4, containing power-of-two step 1/8, symmetric
4-bit code 6. Let u contain 64 positive and 64 negative unit entries, and
take residuals `r_A=(u,u)/256` and `r_B=(u,-u)/256`.

Both sources `x=q-r` are exactly BF16. Each K128 half has identical source
histograms, means, extrema and residual magnitudes in the two cases. Coarse
outputs are identical. Nevertheless, the first case has squared relative
error `1/36865`, while the second error is zero. Budget `1/256` separates them.
The degree-one matching `(i,i+128)` observes all nonzero off-diagonal Gram
entries and gives the exact error form; the scalar bound misses cancellation.

This is a numerical capability witness with 128 scalar correlations per row,
not an observed neural workload, native INT4/INT8 implementation, measured
array schedule, total-energy saving or novelty proof. Current eight-bit
hardware is FP8; an integer matrix path requires its own contract. Native
rounding, buffering and vector-rate costs remain unvalidated.

## Evidence and next decision

[Run 48943470965](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48943470965),
job150533685617, source `75ff55f197d6623758bfd1a6149d43fe90465994`, passed on
the first attempt: four tests, independent literal-integer replay of all ten
forms/twenty aliases/1280 degree decisions, plus the dense BF16 witness.
Tests also exhaust all four-vertex graphs and ternary residual vectors for
the upper-bound and lower-bound properties. No new neural model, parameter
download, activation replay or random sampling was performed.

[Complete statistics](statistics/2026-12-12-sparse-correlation-screen/README.md)
retain every diagonal, absolute row sum, sorted-edge prefix, class bound,
decision, alias and source hash, together with the independent audit and exact
successful job log. Hosted CPU durations are not target-chip measurements.

A next discriminating question is the maximum possible *relative improvement*
from observing at most d correlations, compared with a strong existing bound
bank. That can use these saved row tables without another Gram square or
neural run. This first experiment neither closes the observer direction nor
justifies an implementation campaign or a main PhD novelty claim.
