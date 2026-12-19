# Causal numerator precision before the final softmax denominator

## Protocol

Transfer the [late denominator and retention question](../2026-12-19-grn-common-arena/README.md)
to a different operator, a stream of softmax/value blocks followed by a
componentwise ReLU. Use exact dyadic unnormalized weights by specifying
logits as integer multiples of log(2), values in the unit interval with
either sign, and an exact denominator. The narrow candidate rounds
block-local unnormalized weights to a four-bit unsigned grid of step 1/8
using ties to even. This is diagnostic arithmetic with a specified
rounding rule and no new accelerator format claim.

Carry a sum of signed error intervals using separate positive and negative
weight residual masses and per-channel value extrema. When a later
block changes the running maximum, rescale both the denominator and the
previous interval by the same dyadic factor. Before discarding the
current exact weights, certify a candidate if every interval endpoint
stays within the absolute tolerance multiplied by the current
denominator. Use exact weights for the current contribution on refusal.
This interval does not use a product of the residual with every value
coordinate. Compare independent local budgets, a greedy check using the exact causal error
as an information-only control, fixed narrow, and an exact offline
subset enumeration. Retain the same wide reference throughout.

Freeze two distinguishing cases. A shared prefix whose narrow error
is 1/17 can have a suffix yielding 1/18 or 1/81 after exact wide
continuation. At tolerance 1/32 the early actions face different
eventual eligibility. In a separate case, ReLU erases the entire
prefix error, but a positive exact continuation activates both outputs
and their difference exceeds 1/64. A certificate based on the prefix
ReLU output alone can therefore release information too early.
Verify these predictions by independent direct evaluation and exact
incremental recurrences. This protocol uses synthetic QK values.

## Results

The shared prefix admits two exact continuations with errors 1/18
and 1/81. A future increase of the normalizer can dilute an earlier
error. The prefix comparison after ReLU can also be zero while
the exact same early quantization causes a final error of 1/49 after
an exact positive suffix. A causal policy needs to protect the
preactivation or prove that the suppression persists on all
allowed suffixes.

| Policy | Narrow blocks counted | Rows outside tolerance |
|---|---:|---:|
| Fixed exact | 0 | 0 |
| Fixed narrow | 1,242 on its 414 passing rows | 98 |
| Local per-block sufficient bound | 768 | 0 |
| Running signed interval | 984 | 0 |
| Greedy exact error observation | 1,100 | 0 |
| Offline subset oracle | 1,433 | 0 |

All 512 rows have three blocks. The last line has access to future
blocks and exact products and can use suppression at the final ReLU.
The greedy exact control does not optimize future choices. No model
prediction frequency is inferred from this enumerated domain.

For the running certificate the old endpoint magnitudes and old
denominator mass are multiplied by the same nonnegative factor.
An exact replacement block adds no numerator error and cannot
reduce the denominator in that frame. This explains why a rejected
candidate leaves a legal continuation. Carrying intervals per
receiver coordinate is a cost. Their extrema can be prepared from
the value block and checked before quantized multiplication. The
test computes both wide and narrow products as verification and for
the exact causal control. The signed guard itself uses residual
masses and value extrema. No duplicate product is required by that
guard.

This construction proves no new softmax identity. It makes a
specific precision decision possible without materializing a full
probability row in the exact model. It leaves finite-format interval
inflation, denominator rounding, scale traffic, preparing value
extrema and timing under shared vector service to subsequent tests.
The wide fallback uses exact weights only for the current rejected
block under the certificate. It never needs a replay of previously
admitted blocks.

## Reproduction

Run `python3 scripts/compare_online_softmax_numerator.py` from the repository root.
[result.json](result.json) contains the witnesses and totals.
[Hosted run 50540001573](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50540001573)
uses [source c442e2e9](https://github.com/Vokerlee/tensor-inference-experiments/tree/c442e2e96bfd52810876f2eb20a936d4c1e692f4).
