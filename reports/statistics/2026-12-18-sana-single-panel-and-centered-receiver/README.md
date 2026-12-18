# Single-panel priority and a channel-mixing receiver

Protocol fixed before replay. Keep the SANA finite gate-and-add reference,
residual allowance and original menu. Compare full gate order and simple
one-panel priorities against native order. Reuse the same producer rows with
a separate imposed centered unit-norm receiver. There use within-prefix
centered energy, not raw prefix energy. Check normalized error with integer
inner products. The native SANA graph has no normalization at this cut.

Forecast. A single gate-prioritized panel should explain much of the SANA
gain. A fixed position may depend on gate ownership across calls. A centered
receiver has different partial-observation guarantees and must retain
values until its statistics are available. Compare bytes and the completed
carrier, without making device timing claims.

Follow-up predeclared after the first result. Explicitly test fixed index
3, which equals the top-gate panel on this capture. Add a scoped retention
ledger with the full packed row kept until centered normalization, no
reread, and a single raw panel slot before encoding. Compare in-place and
out-of-place peaks with 1.5 and 2 KiB budgets. This is a feasibility
sensitivity for the modeled carrier. It does not prescribe a runtime
spill policy or change the mathematical graph.

## Results

The gate points to N128 panel index 3 in every captured row. Fixed
panel 3 therefore equals the gate-first policy here. It improves
733 out of 896 diagonal cases and regresses in 20. Unlike LTX,
moving the last panel first is worse than native order in aggregate.

| Order | Diagonal receiver | Imposed centered unit-norm receiver | Centered rows exceeding 2 KiB in-place / out-of-place |
|---|---:|---:|---:|
| Native | 1,486,638 B | 1,486,764 B | 86 / 100 |
| Full gate order | 1,266,884 B | 1,266,190 B | 52 / 62 |
| Panel 3 first / gate-first | 1,264,422 B | 1,263,602 B | 49 / 59 |
| Last panel first | 1,530,614 B | 1,530,362 B | 80 / 309 |
| Middle panel first | 1,541,134 B | 1,541,134 B | 82 / 337 |
| Reverse | 1,582,392 B | 1,582,266 B | 136 / 536 |

The two numeric columns represent different declared receivers.
Compare ordering effects within each column. The diagonal receiver is
the previously modeled BF16 product and BF16 addition. The mixing
counterfactual centers that output and normalizes it to unit norm with
zero epsilon, using a distinct common accuracy contract at 1/256.
It is not a replay of a native SANA normalization layer. The sum of
centered squares within each observed prefix is a lower bound on
centered energy after all channels arrive. Multiply it by
tau² minus tau⁴/4 to bound admissible squared error before normalization.
The replay proves the final angle test exactly by integer arithmetic
on every compressed row. The known zero-error wide representation is
always available. Full-width storage is 2,064,384 B across all rows.

At 1.5 KiB, 221 centered-policy rows with fixed priority have a
completed record larger than the cap. The count is 240 in-place and
714 with separate source and destination storage. At 2 KiB these
counts are 39, 49 and 59. Even at 2 KiB the fixed-priority plan is not
a uniformly feasible schedule. Its worst in-place peak is 2,304 B
versus 2,178 B under full gate order and 2,304 B in native order.
The ledger keeps all compressed panels live until normalization.
It does not include moment reduction scratch, actual normalized
output storage, concurrent rows, external spilling or bank conflicts.
The fixed priority saves bytes in aggregate but does not displace
full gate order under every cap or lifetime condition.

## Verification

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50309243747)
matches all previous native and gate-order choices and validates the
centered angles, fixed controls and storage ledgers. A first successful
run established the gate location and the centered rows before adding
the fixed index and two transient budgets. Use PYTHONPATH=scripts
with this directory's replay.py and --output ending in .json.gz.
The result capsule and complete compressed log are retained.
