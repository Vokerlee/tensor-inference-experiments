# Separating mass information from greedy precision placement

## Protocol

Reuse the [archived probability/value rows and precision menu](../2026-12-20-attention-prefix-mass/README.md).
Keep K64, nearest-even four-bit probabilities, the signed centered
receiver enclosure, tolerance denominator 64 and original key order.
The action for each tile is either the unchanged operand or the
certified low representation. Use three nested offline optimizations.

1. Require the error enclosure to fit at every tile boundary under
   mass seen up to that boundary.
2. Require it to fit at every boundary under the full eventual mass.
3. Require it only at the final boundary under the full mass. Verify
   this control against the previously published joint optimum.

Add an intermediate control with a promised lower bound of half the
total mass before source arrival, then the greater of that promise
and observed mass. Derive the promise retrospectively solely to
compare information levels. The search knows the entire sequence
of tiles in all four optimizations. Their differences isolate the
effect of the constraints at an identical planning information level.
They do not estimate the performance of a new causal selector.
Independently enumerate masks for shortened rows as a control on the
solver and check the produced modes against direct exact products.
The metrics count positions and logical formats. Preserve fixed
transmission and tiling costs as a separate question.

Prediction. Known full mass cannot lower the optimum. Omitting
intermediate constraints cannot lower it either. Any reversal of
the greedy counts between policies is therefore explained by their
selected histories. The replay should identify whether removing
eager commitments is a stronger opportunity than revealing the full
normalizer.
