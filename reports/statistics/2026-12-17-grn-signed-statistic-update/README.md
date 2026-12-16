# Signed statistic updates through learned GRN and FC2

The [archived GRN-to-FC2 replay](../2026-12-16-archived-grn-fc2-credit)
retains a fixed original normalization gain. Here the gain
is recomputed from the candidate activation, so narrowing
one input panel can change the other panel's downstream
contribution. The experiment uses three native stage-0
ConvNeXt V2 GRN inputs, their captured channel gains and
biases, and the matched prepared W8 projection banks. All
three tensors cover 56×56 spatial positions and 384 channels
on one archived image. The wide source rounds the captured
FP32 values to BF16. Results use the native GRN graph
with real arithmetic, followed by the frozen decoded W8
projection and its prepared offset. The pinned framework's
exact execution order for GRN and FC2 is outside this replay.

The candidate applies symmetric nearest-even INT8 or INT4
with one covering dyadic scale to each spatial row's
first 256 and final 128 source values. Three independently
compared actions encode the first panel, the last panel, or
both panels. The causal statistic is accumulated before
the whole GRN receiver and the following matrix
multiplication. Twelve positions per input are used for the
downstream error checks. The GRN coefficient and gain
replacement proof uses the entire spatial source.

## What can be determined from the signed updates

Let \(S_i\) be the original squared channel norm and let
\(T_i=\sum_p (q_{pi}-x_{pi})(q_{pi}+x_{pi})\) be its exact
signed change. If \(S_i>0\), set \(t_i=T_i/S_i\). Concavity
and the chord on \([0,1]\) enclose the normalized norm
change \(\sqrt{1+t_i}-1\) between the two ordered values
\[
    \frac{t_i}{2+\min(0,t_i)},\qquad \frac{t_i}{2+t_i/2}.
\]
The bound uses the original norm enclosure and the signed
energy change. It avoids a square root on the new energy.
For raw norm difference \(\Delta_i\), original normalized
coefficient \(n_i\) and new shared denominator \(\nu'\),
the normalized difference is
\[
    \frac{(1-n_i/C)\Delta_i
           -(n_i/C)\sum_{j\ne i}\Delta_j}{\nu'}.
\]
Separating the same index from the shared mean preserves
its dependence on the numerator. The observer retains
both signs and includes the unmodified channels in the
new shared denominator. Controls use unsigned change
bounds, tight local signed bounds with an unsigned mean,
fully signed bounds, and an exact-root enclosure.

In the both-panel INT8 case, the unsigned control certifies
0 of 36 sampled GRN vectors at relative norm tolerance 1/32.
Tightening the local norms but keeping the symmetric mean
allows 21. The fully signed bound allows 23, matching
the exact-root control and the realized comparison in
this sample. Only the channel-level signed energy
statistics and the captured representation are used in
these bounds. No exact receiving matrix result is needed
for this GRN comparison.

## Why an unchanged source panel can change its matrix contribution

For an untouched channel, \(q_{pi}=x_{pi}\) and \(\Delta_i=0\).
Its normalized gain still changes with the new shared mean.
The corresponding output error at GRN is
\(-x_{pi}\gamma_i n_i\,(\nu'-\nu)/\nu'\), and the learned
projection then mixes it with the error from the changed
panel. The replay checks both partial projection errors
and their signed cross term against the combined error.

For INT8 on the first 256 channels, all 36 sampled positions
have a nonzero contribution from the unchanged tail after
the norm update. The partial projection errors have a
negative cross term at 12 positions. At tolerance 1/64 on
the FC2 output, fixed original gain would pass 22 of 36;
recomputing the gain passes 21. The certified spectral
upper bound still admits zero at this tolerance, even with
the exact FC2 reference norm supplied. Tightening the
GRN statistic alone therefore does not close the
matrix-output admission gap in these cases.
For block 1, spatial position 0, the original-gain control
has relative FC2 error 1.51875% and the recomputed-gain
route 1.56575%, on opposite sides of the 1/64 budget
(1.5625%). These are comparisons against the same wide
source and weight reference.

## Whole-map certification of a gain approximation

For the same retained tensor \(q\), replacing its exact
recomputed gain \(a'_i\) by \(\widetilde a_i\) introduces
whole-map squared error
\(\sum_i(S_i+T_i)(\widetilde a_i-a'_i)^2\).
The vector observer can certify this from channel energies
and gain enclosures before FC2, without reevaluating
spatial outputs. The denominator of the relative
certificate uses a lower bound on the recomputed GRN
output norm, including its affine offset. The extra error
from replacing the gain is separate from the error caused
by activation encoding itself.

The replay compares keeping the original gain, a first-order
correction, the midpoint of the rational norm-change interval,
and two first-order variants using dyadic reciprocals selected
by integer comparisons. The common output normalization still
requires one shared denominator. The dyadic reciprocal variants
avoid per-channel division in the approximation to the norm
change; the error-audit calculation still uses rational
intervals. Target implementation cost and roundoff of an
implemented approximation need separate evaluation.

| Gain replacement | Worst certified added RMS error, INT8 | INT8 cases certified at 1/4096 | Worst certified added RMS error, INT4 |
| --- | ---: | ---: | ---: |
| Keep original gain | 0.4014% | 1 of 9 | 15.0403% |
| First order, reciprocal rounded to power of two | 0.0531% | 4 of 9 | 4.8406% |
| First order, dyadic reciprocal with three fractional mantissa bits | 0.0101% | 9 of 9 | 4.2229% |
| First order, exact reciprocal | 0.0071% | 9 of 9 | 4.2279% |
| Midpoint of rational norm-change interval | 0.0020% | 9 of 9 | 1.3714% |

Upper errors are rounded outward for presentation. Each
column covers three complete feature maps and three
precision placements per map. The target 1/4096 is about
0.0244%. The certified error is only the addition from
gain replacement on an already encoded input. The much
larger error of INT4 activation encoding is not removed
by the gain correction. In the sampled INT4 positions,
even exact recomputation fails the 1/32 full GRN-to-FC2
comparison for every action.

## Physical prerequisites

The reference activation contains 1,204,224 values per
invocation. A BF16 copy has 2,408,448 bytes. Encoding the
first 256 channels to INT8 while retaining the last 128
as BF16 gives 1,605,632 code/value bytes before headers
and alignment. These sizes describe storage only. A
controller consulting the complete GRN statistic cannot
release the wide representation before it can recover a
wide fallback. Holding the BF16 and mixed payloads
together already requires 4,014,080 bytes before other
state. The recorded 2 MiB operand memory is insufficient
for those two complete payloads. A wider-memory spill,
early irrevocable schedule or recomputation requires a
distinct service model.

For signed correction, the encoder can share an original
energy accumulator with the existing reference path and
accumulate a signed energy change per channel. If only
recomputed gain is required and the design can directly
accumulate encoded energy, that design does not need
both accumulators. The reciprocal comparison exposes
one way to approximate an additional gain update when
original norm information is already available. It
does not establish a hardware energy or latency saving
against the direct recomputation baseline.

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49935179277)
checks 4,160 signed norm-change cases and 512 reciprocal
rounding cases. It matches the earlier numerical results
from the three prior runs. The [index](index.json) binds
all four logs and the three part records to the 18
frozen inputs. Only the original archived arrays from
one image were used.
