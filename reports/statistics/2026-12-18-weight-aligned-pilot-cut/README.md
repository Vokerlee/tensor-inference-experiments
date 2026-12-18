# Weight-aligned pilots before a saved GEMM operand is discarded

The original LTX archive omits exact convolution weights. Transfer the
certificate to the [versioned learned ConvNeXt V2 panel](../2026-12-16-learned-column-observer),
which preserves the weights, bias and matched input rows. The
RMS receiver is imposed on the archived linear output. It is not
the native FC2 downstream graph. Use the same fixed dyadic arithmetic,
48 sampled rows, exact bias and RMS epsilon from that protocol.
Test full-operand 4-, 6- and 8-bit codes with a scale per K256 block,
and exact BF16 as a fallback.

Before the matrix issue, compute selected output coordinates of the
reference, and optionally of the rounding residual. Select output
rows by weight energy only. Let P select those output coordinates.
The reference energy lower bound is the energy of the pilot outputs.
For the error upper bound compare a whole-weight Gershgorin bound
times input residual energy with a disjoint sum: exact pilot
residual energy plus a Gershgorin bound for the unobserved output
Gram matrix times the same input residual energy. Take the smaller
upper bound. Validate against exact relative error after RMS, never
against a calibration label used in the decision. Include the
two diagnostic oracles that substitute the exact reference energy
or exact propagated residual energy, one substitution at a time.
Compare with the strongest fixed single width that passes all samples
and with the freely selected pointwise exact oracle.

The retention comparison prices each selected K256 code using packed
data and two scale bytes. Exact fallback needs the unmodified raw
row until the decision. A separate encoded destination may coexist
with it. Charge no shared weight array twice, but report the pilot
weight reads and vector MACs as required new service. Use three
observation counts plus the full output-coordinate control. The
full pilot is an accounting and mathematical endpoint, not a cheap
candidate. Test 1/32, 1/64 and 1/128 relative error without retuning
the observer. A planned diagnostic refinement replaces the Gershgorin
upper bounds by the tightest of the induced row-sum bounds of
the first, second and fourth Gram powers. An integer Rayleigh
quotient supplies a lower bound on the best multiplier. Using
that lower instead of the true multiplier is deliberately
optimistic and measures the residual-energy formula's ceiling
even when the full reference energy is available. If the bound fails only because both norms must be
known more precisely, favor an altered cut or shared representation
over tuning scalar thresholds.
