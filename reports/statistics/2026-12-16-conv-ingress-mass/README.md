# Streaming signed-mass intervals for receiver certificates

The experiment encodes bounds on the positive and negative operand
masses. A 128-word beat is observed as part of a 256-channel spatial
position. Its maximum magnitude selects a dyadic scale carrying (b)
magnitude bits per lane. When a later beat requires a larger scale,
rebase the earlier lower and upper counters by floor and ceiling.
Each new value adds its floor and ceiling to the counters for its sign.
The scale is shared by the two sign classes.

After observing (n) lanes an interval width is at most (n).
For a nonzero previous integer width, outward division by an integer
power of two cannot grow it. Rebasing an occupied zero-width interval
can introduce one count of uncertainty. A later rounded contribution
adds at most one count. The lower counter stays below or equal to
(n(2^b-1)). A 256-lane record thus uses two lower counters of
(b+8) bits, two nine-bit widths and a nine-bit exponent header.
The transported-only control first sums at full precision and then
rounds each mass outward. Its payload is smaller in this comparison.
Its reduction retains the full-precision input range until final
encoding, while streamed accumulation uses finite-width counters
after each beat.

For a coefficient interval ([ell,u]), positive and negative
masses (P,N) give the bounds (ell P-uN) and (uP-ell N).
Bounds on (P,N) are substituted with the direction required by
each coefficient's sign. This lets the same encoded statistics
support a preactivation sign in convolution or a bound on the
attention value product error. The two uses have different
availability conditions.

## Convolution readout and dispatch

The [causal omission study](../2026-12-16-conv-causal-omission/README.md)
supplies 64 captured SANA/LTX tiles and synthetic positive and
signed filters. The metadata is collected once per spatial
position before its uses in overlapping windows. Direct spatial
coefficients give a sign certificate that also applies to the
exact Winograd lowering. With both sites of a pair sealed, a
packet can be omitted when its contribution vanishes in the
combined affine ReLU readout. An unresolved site with nonzero
gain prevents that omission. The separate per-coordinate rounding
control also requires the earlier lattice certificate for any
changed active coordinate.

The service model has one incoming beat per tick, independent
pipelined reduction, one metadata link, and a bounded number of
site certifiers. Records occupy whole metadata transfer ticks.
Sign verification can overlap work once all nine spatial records
for a site arrive. The baseline uses 32 ticks of ingress plus
16 ticks of fixed Winograd preparation. Direct convolution starts
at its ingress boundary. A nonblocking policy switches only if
the certificate is available at the original start time and
supports omission. Otherwise the baseline dispatch begins at
its original time. The replay also evaluates waiting for
metadata and always charging the decision. Preparation, wire
width, reducer latency and certifier throughput are explicit
model parameters.

## Attention error transfer

The secondary control reuses 36 previously selected two-query
pair/rate cases from the [common path guard](../2026-12-16-attention-common-path-guard/README.md),
with 26 candidate paths for each. The same signed-mass encoder
processes residuals of the **declared** FP8 packet quantizer.
Extrema of each represented value coordinate turn a decoded mass
interval into a signed product error interval. Sum across packets
before applying the receiver tolerance. In this experiment a
preview must generate the probability residuals before encoding
them. The attention comparison tests numerical discrimination
and the existing service witness. It gives no free-ingress timing
credit to alternative quantizer previews.

## Results

The expanded audit checks 16,384 streamed prefix intervals, 6,144
nesting comparisons across precisions and 8,192 convolution
readouts. It independently reconstructs dyadic rebases and the
ready times of the producer, metadata link and certifier.
The attention transfer adds 9,360 candidate-row-receiver
checks.

For ordinary ReLU contrast with positive Winograd filters,
one and two streamed magnitude bits do not certify packet
omission on the tested tiles. Four bits enable omission in
6 of 32 cases, and eight bits in 16 of 32. The 64-bit-per-tick
metadata profile with a one-tick reducer initiation interval
has the corresponding 6 and 16 no-wait wins under the fused
readout contract. Neither format admits these ordinary
contrast omissions under the per-coordinate rounding
contract. Its lattice check uses an additional raw-scale
bound and trailing-bit statistic. The declared mass payload
does not price these additional lattice facts.

At the 28-bit-per-tick boundary, the 51-bit record occupies
two transfer ticks and the 59-bit record occupies three.
The four-bit record retains the six no-wait contrast wins.
The eight-bit record loses all of them despite admitting at
least the same omitted packets. Across the two ordinary fused
readouts the audit finds 12 such deadline reversals. In the
representative LTX-128/9 contrast case, the two certificates
both authorize omitting planes 1, 5, 9 and 13. The four-bit
certificate arrives at tick 38 and the eight-bit certificate
at 54, with baseline matrix readiness at 48. The no-wait
schedule finishes at tick 97 with four bits and at the
fallback time of 112 with eight. Waiting for the eight-bit
record would finish that particular tile at 103. The no-wait
policy avoids a late decision when its result is unknown.
The deadline reversal depends on whole-record transfer;
bitstream packing is a different metadata service model.

For attention, exact signed masses admit 684 of 936 candidate
comparisons. The streamed one-, two-, four- and eight-bit
profiles admit 405, 432, 516 and 672 respectively. The
existing common-path service witness certifies 1, 1, 4 and 4
strict improvements, compared with 4 for exact signed masses.
Thus higher precision improves the numerical menu here, while
the observed service decision saturates at four bits for that
particular path family. These counts compare residual
enclosures and declared service. They do not measure the
cost of producing alternate probability packets.

The [first hosted attempt](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49850897248)
exposed a missing archived input in sparse checkout. The
[second attempt](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49851105114)
exposed an empty all-BF16 residual case in the auditor.
The [corrected run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49851456105)
verified the paired operator replay. The
[expanded run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49852056899)
adds nested intervals and the metadata deadline control.
The [archive index](index.json) binds its inputs, code and
retained audit. The modeled data path and service parameters
remain a software certificate experiment.
