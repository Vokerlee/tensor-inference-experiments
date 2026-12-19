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

## Results

The solver reproduces the earlier 24,555-position signed terminal
optimum on every row. The feasibility checks for shortened prefixes
agree with independent enumeration. The sum is across 48 captured
rows with 30,960 positions.

| Constraint | Optimal narrow positions | Earlier greedy positions |
|---|---:|---:|
| Each prefix, accumulated mass | 22,192 | 22,064 |
| Each prefix, half-mass promise and accumulated mass | 23,856 | — |
| Each prefix, full mass | 24,555 | 22,369 |
| Terminal, full mass | 24,555 | — |

With the same all-tiles foresight and numeric menu, revealing total
mass raises the attainable position count by 2,363. The gap between
the greedy seen-mass rule and its optimal prefix-constrained plan
is only 128 positions. The half-mass floor recovers 1,664 positions
of the 2,363 gap, about 70%. Neither fact alone establishes the value
of a real-time observer. The half-mass floor is produced from
future information in this control. An implementation needs a
computable lower bound available before the relevant tile commits.

Revealing mass changes 15 of 48 optimal selections' scores. The
largest increase is 315 positions for resolution 512, call 11,
head 0, query 3. Seven rows show the opposite ordering with the
greedy policies. The exact optima never reverse. At full mass the
prefix-constrained and terminal-only optima agree on every row.
Consequently these samples supply no additional score gain from
temporarily exceeding an already known total error budget.
This comparison holds the signed certificate and quantizer fixed.
It does not exclude temporary violations benefiting other graphs
or larger menus.

A practical next comparison needs the lower mass estimate before
commitment, the best fixed bound obtainable from upstream
structure, and the memory and service cost of its extraction. In
particular, assigning a promise from the observed future values
cannot serve as a hardware interface. Logical positions also do
not determine throughput in the presence of scale or packet
constraints.

## Reproduction

Run `python3 scripts/compare_attention_mass_oracles.py` from the repository root.
[result.json](result.json) records the optimal masks and visitation
counts. [Hosted run 50540687846](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50540687846)
uses [source 01c666de](https://github.com/Vokerlee/tensor-inference-experiments/tree/01c666de114b09ad3cc2a514cfc860a34af84a68).
