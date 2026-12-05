# Bound-derived sign storage is a limited component on these sources

The exact packed-code implementation works, but this source gate weakens it as
a research priority. It saves 16.08% of the declared 4-bit representation,
2.68% at 5 bits and essentially nothing at 6–8 bits. Stronger general lossless
code controls have smaller calculated sizes at every width; their hardware
costs are not measured here. No energy or whole-network improvement follows.

## Mechanism and matched controls

The same eighteen native pre-GRN tensors used in the
[affine controls](2026-12-05-affine-source-controls.md) contain 8,580,096 values.
Each row/K256 group uses the smallest containing binary step s and ordinary
symmetric b-bit round-to-nearest-even codes q. A declared source bound c gives
q>=0 whenever c>=−s/2, including the exact negative-half tie. Such codes fit
b−1 unsigned bits. The decoder derives the width from the existing exponent
and bound, without a new row mode or an offset correction. It zero-extends to
the existing INT8 receiving lane; native signed low-bit matrix support is not
assumed. This is a conditional application of known lossless code narrowing.

The supplied c=−0.25 is checked against every captured value. It is not inferred
as a global hardware-function guarantee from these samples. Bounds after
residual addition, normalization or a gated product need separate justification.
Signed-width32 and base-delta32 controls use these exact same codes and scales.

|Source bits|Bare signed codes + scales, B|Bound format, B|Reduction|Signed-width32, B|Base-delta32, B|
|---|---:|---:|---:|---:|---:|
|4|4,366,488|3,664,142|16.0849%|3,534,564|2,936,548|
|5|5,439,000|5,293,166|2.6813%|4,545,368|4,020,968|
|6|6,511,512|6,507,950|0.0547%|5,591,912|5,060,692|
|8|8,656,536|8,657,118|−0.0067%|7,723,524|7,193,628|

The bound predicate selects 26,099/5,276/138/0 groups out of 38,220, respectively.
They cover 65.5403/13.6517/0.3864/0% of valid values. In every case the predicate
already reaches the exact nonnegative-group oracle on these codes. A tighter
runtime minimum cannot admit additional groups without changing the format or
quantizer on this capture. Whole-network validity of the 4-bit quantizer remains
unestablished; code identity alone does not supply it.

## Accounting and implication

The implemented bound format charges payload, INT16 scales, a UINT32 group-plane
directory and five policy/bound bytes. Bare signed coding omits the extra bound
directory. Both stronger controls count 32-code cells, tag bytes and the same
scale headers; base-delta also charges its base. Those are complete declared
sequential counts, not hardware encoders. Min/max acquisition, routing and
decoding could favor the simpler bound method, but no such advantage was tested.
Sequential row cursors do not provide free random access. Alignment, physical
transactions, ports, causal buffers and receiver work remain separate costs.

The [complete evidence](statistics/2026-12-05-bound-source-storage/README.md)
preserves every case and both logs. An independent NumPy bit parser reproduces
all payload codes, exponents, diagnostics and counts against original FP32
sources. Corruption tests reject altered bytes, directories, exponents and
counters. This confirms implementation correctness and the weak measured gain.

At currently useful 6–8-bit source widths this variant offers negligible
representation savings here. It remains a possible cheap format component,
rather than a standalone optimization claim. Additional full-network runs or
engine implementation are not justified by this gate alone. The result
motivates broader joint source/layout/convolution comparisons with strong
lossless controls, including existing generative-decoder captures.
