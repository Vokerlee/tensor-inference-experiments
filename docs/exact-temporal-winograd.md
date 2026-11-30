# Guarded temporal Winograd on an unchanged integer representation

`exact_temporal_winograd.py` compares temporal F(2,3) with a direct grouped
reference using identical source/weight codes. Filtering algebra is established
([Lavin and Gray](https://arxiv.org/abs/1509.09308)); the experiment concerns
representation legality and numerical execution boundaries.

Four source frames produce two output frames. Source scales are frame-local;
weight scales are shared across the three temporal taps for each K/output
group. A guard aligns source codes exactly to a common power-of-two anchor,
forms the integer temporal transform and checks that every operand fits INT8.
Prepared weights also require a range check. Unsupported groups use the direct
path. The guard performs no matrix multiplication.

The transformed source vectors are `(x0-x2, x1+x2, x2-x1, x1-x3)` and weights
are `(w0, w0+w1+w2, w0-w1+w2, w2)`. For their four integer dot products,
inverse numerators are `2*p0+p1+p2` and `p1-p2-2*p3`, with half the common
source/weight scale. Symmetric INT8 and K<=256 bound each numerator below
`4*127**2*256 < 2**24`; the declared FP32 operations can therefore preserve
integer results exactly. Exponents are currently restricted to [-50,50] to
avoid overflow/underflow concerns. Cross-K accumulation order is unchanged.

This is a grouped direct-reference contract, not a claim of bit equality to
an arbitrary convolution implementation. The CUDA oracle additionally requires
full FP32 accumulation without reduced-precision BF16 reductions. Initial
verification is on CPU; target hardware arithmetic remains a separate check.

One sufficient headroom example uses 6-bit signed source/weight codes. At most
one bit of source exponent spread gives aligned source magnitude<=62 and
transformed magnitude<=124; transformed weights have magnitude<=93. That
example does not establish acceptable 6-bit model quality. The actual guard
also accepts other representable cases.

The primitive counts four versus six dot products per row/K group. **Compare
against packed direct convolution**: the simple ratio agrees for fully occupied
C/K-aligned reductions. Channel tails can be packed across temporal taps and
may remove that advantage. This prototype does not price tails, mode switching,
weight loads, transforms or storage. Four transformed weight planes replace
three original tap planes, increasing potential weight payload by one third.

A future-frame perturbation test changes the guard's decision while leaving
the earlier output identical. Exact path selection can preserve the temporal
dependence of the quantized reference, but pairing outputs can add one frame
of lookahead latency. Respect causal chunk boundaries and application latency;
the algebra does not make buffering free. No full-video quality, accelerator
speedup, energy saving or novelty is established by the primitive tests.
