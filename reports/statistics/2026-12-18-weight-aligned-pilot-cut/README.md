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

## Results

Counts below concern whole-row 8-bit reconstruction.

| Relative tolerance | Exact reference comparison | 4 paired pilots | 16 paired pilots | 64 paired pilots | 128 paired pilots |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1/32 | 48 | 33 | 33 | 43 | 48 |
| 1/64 | 48 | 0 | 0 | 5 | 48 |
| 1/128 | 44 | 0 | 0 | 0 | 44 |

At 1/64, substituting the exact reference energy alone changes
the 4 / 16 / 64 admissions to 0 / 1 / 5. Even granting exact
reference energy and replacing each spectral multiplier with
its optimistic integer lower bound yields only 5 / 6 / 7.
Using the exact spectral multiplier within this residual formula
cannot certify more than those counts. The remaining geometric
bound applies the worst direction to all input residual energy.
Conversely, substituting the exact mapped residual energy with
only four reference pilots admits all 48. The result identifies
the residual direction as the binding unknown in this
particular panel and certificate. It does not exclude other
ways to use the same pilot statistics or to observe output
direction cheaply.

At 1/32, four reference pilots with a spectral bound on the
unobserved residual admit 7 rows. Adding the four residual
pilots raises admission to 33. Those mixed certified rows
retain 48,582 B, versus 73,728 B for fixed BF16 and 37,152 B
for the retrospective fixed 8-bit control. A fully informed
dynamic 6/8-bit route needs 28,512 B. At 1/64 the fully
informed route needs 36,384 B, just 768 B less than fixed
8-bit. At 1/128 no fixed tested low width passes every row;
the fully informed route uses 40,200 B with 44 8-bit rows and
four BF16 fallbacks. Pilots with at most 64 output coordinates
retain all 73,728 B at this tolerance. The 128-coordinate
control reproduces the oracle's 40,200 B but uses two
output-wide products to obtain its certificate.

A paired pilot of four output coordinates for one candidate
uses 6,144 dense scalar MAC terms per row, compared with
98,304 terms in the original product. At a hypothetical
128 terms/tick this costs at least 48 ticks before reads,
reductions and dispatch. One 8-bit retained row uses 774 B
instead of 1,536 B. For two serialized transfers at 32 B/tick
this saves 46 ticks even when the row is always admitted
(`2 * (ceil(1536/32) - ceil(774/32))`). Thus those paired
pilots cannot pay for themselves by that transfer alone in
the declared serial model. Overlap, wider modes or a
different memory hierarchy change the comparison. The
raw source remains live before the decision. In a separate
destination the 8-bit transition also occupies 774 B
alongside its 1,536 B source. The experiment reports payload,
not an end-to-end allocator or an energy measurement.

Run from repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-weight-aligned-pilot-cut/replay.py --output /tmp/weight-aligned-pilot-cut.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50316632754)
checked exact integer controls, all 48 input rows, weight-only spectral
bounds and all certificates. The initial result export failed while
sorting mixed string and integer counter keys. The corrected export
completed before the spectral refinement. The final replay includes
the refined upper and lower bounds. [Evidence](evidence.zip) contains
all rows and [the hosted log](hosted-log.json.gz) preserves provenance.
