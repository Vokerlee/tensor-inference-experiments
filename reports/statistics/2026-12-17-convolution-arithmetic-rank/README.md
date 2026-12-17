# Arithmetic-domain limits for convolution lowerings

Consider one input channel and one filter whose tap values remain symbolic.
For fixed output positions (P) and supported taps (S), each output adds
\(y_p=\sum_{t\in S}x_{p+t}w_t\). A uniform bilinear lowering computes
products of fixed activation and filter linear forms and reconstructs the
outputs linearly. This covers direct evaluation, Winograd decompositions
and support-specific factorizations under their respective arithmetic
contracts. It leaves out nonlinear or data-dependent transforms. The
constants are allowed to be integers, exact dyadic rationals, or rationals
as specified. The variable products are counted separately from the fixed
linear transformations.

## The lower bound depends on the allowed coefficients

The source flattening has rank \(|P+S|\). Its columns have disjoint support,
and the column for each required source site has a nonzero entry. Over the
rationals this bound is attainable. Choose an integer projection that is
injective on the distinct source coordinates and span the source space by
evaluating geometric sequences along that projection. This is a Vandermonde
basis. Convolution on each geometric source vector evaluates one filter
linear form times a fixed output vector. The resulting decomposition uses
one variable product per source coordinate.

There is a second bound over the field with (q) elements. For each nonzero
filter direction the linear map to the \(|P|\) outputs has full row rank.
A row dependence would multiply the nonzero filter Laurent polynomial by
a nonzero Laurent polynomial whose coefficients encode the dependence.
A product of two nonzero polynomials cannot vanish in that ring. A filter
linear form contributes on at most (q^{|S|-1}) of the
\((q^{|S|}-1)/(q-1)\) projective filter directions. Counting active products
over all directions yields

\[
r\ge \max\left\{|P+S|,
 \left\lceil\frac{|P|(q^{|S|}-1)}{(q-1)q^{|S|-1}}\right\rceil\right\}.
\]

Integer coefficients transfer to a field by reduction modulo two. Dyadic
coefficients transfer by reduction modulo three, where two has an inverse.
For a (12\times12) output and (3\times3) filter, the rational minimum
is **196** products. The bounds are **288** for integer coefficients and
**216** for dyadic coefficients. The last two figures are lower bounds.
Field-dependent bilinear complexity has established precedents.
[Winograd, 1977](https://doi.org/10.1007/BF01683270).

## Attainable counts for two taps

On a chain of (m) outputs (y_i=ax_i+bx_{i+1}), partition into blocks of
two outputs over the integers and blocks of three over the dyadics. For two
outputs the shared product is (x_1(a+b)), and the other products are
\((x_0-x_1)a\) and \((x_2-x_1)b\). The four-product dyadic construction for
three outputs uses the two half sums or differences
\((x_2\pm x_1)/2\) multiplied by \(a\pm b\), and the two boundary products
\((x_0-x_2)a\) and \((x_3-x_1)b\). The short final blocks use the corresponding
smaller construction. These counts attain the field bounds for every
chain length, giving \(m+\lceil m/2\rceil\) over the integers and
\(m+\lceil m/3\rceil\) over the dyadics.

For a (2\times2) output tile the two-tap dependencies form paths of at
most two edges. Pairing adjacent edges on a path attains the footprint bound
with integer coefficients. The verified counts for all 36 two-tap masks of
a (3\times3) filter, with all four outputs requested, are as follows.

| Tap relationship | Products per tile | Masks |
| --- | ---: | ---: |
| Adjacent along a spatial axis | 6 | 12 |
| Adjacent diagonally | 7 | 8 |
| Separated by two sites along either axis | 8 | 16 |

The three-output construction also provides a finite-format control.
Before accounting for the fixed half factors in metadata, every transformed
sum or difference of symmetric INT4 codes lies in \([-14,14]\). A whole
packet of these integer sums or differences has an exact shared power-of-two
scale if its maximum magnitude is at most seven or if every entry is even.
An exponent that can represent the chosen scale is assumed. The audit
verifies all 24,389 three-lane packets in this interval; it assumes no
distribution for actual network activations.

These are variable scalar product counts under exact arithmetic. A
systolic array schedule must additionally account for supported packet
layouts, bank service, transformed weight traffic, finite-width partials,
and the error at the observing vector operation. See the [matched learned
convolution schedules](../2026-12-17-ltx-banked-lowering-schedule) for an
example of that comparison on sampled regions.

## Reproducible checks

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50149170950)
verified 19,171 binary filter specializations, 1,071 sampled projective
incidence and specialization cases, 1,296 chain coefficient identities,
and 4,352 coefficient identities spanning 540 two-tap output/tap geometries.
The [manifest](index.json) binds the exact hosted revision, workflow, code,
original log, and machine-readable result. The algebraic proof provides
the scope beyond the enumerated controls.
