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
coordinate. Compare independent local budgets, the exact causal error
as an information-only ceiling, fixed narrow, and an exact offline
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
