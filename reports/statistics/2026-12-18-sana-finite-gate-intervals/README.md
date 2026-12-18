# Finite error intervals for the SANA gate-and-add cut

Frozen comparison. Test whether a decoded narrow code and its stored scale
allow useful admission after original panel deletion when the BF16 skip and
gate are known. Compare exact reference arithmetic, certified separate and
joint relative-error bounds, the archived real-arithmetic range rule and the
strongest offline payload achievable inside the same candidate menu. Report
violations at the declared two-round BF16 receiver. The prior physical cost
model is not reused as timing for interval observers.

Prediction before the run. Coupling numerator and denominator should tighten
some tests but might leave decisions unchanged as reference credit accumulates.
If cell information admits little compared with exact reference information,
defer a hardware observer and explain which lost data matters. If it approaches
the full-information control, test prices and a valid recovery policy before
discarding the original source.

Follow-up predeclared after the code-only run. Intersect each scalar code
cell with the signed residual range of its group of 32 original lanes.
Round both endpoints outward into signed byte counters at a step determined
only by the stored scale and codebook. Charge all eight bytes per packed N128
panel until its reader. This preserves a small piece of information from
original samples and has no access to the realized skip while collecting
the ranges. Keep interval arithmetic and the exact offline menu unchanged.

## Results

The receiver rounds the gate-times-carrier product and then its sum
with the BF16 skip to BF16, using nearest-even on both operations.
This is the previously declared finite receiver. It is not a trace of
the native kernel's rounding order. The same decoded operands, scales
and reconstructed candidates are used in each comparison.
The interval follows all original lattice values that could give the
stored code under its selected scale. It allows a superset of BF16
inputs and all lanes independently. The reference arithmetic control
recomputes the archived true code-dependent finite error.

Each greedy route selects from INT4, INT8, E4M3FN and exact BF16.
As each N128 panel becomes available together with its skip,
the router can debit the error budget supported by that prefix.
For integer reciprocal tolerance D, the paired certificate accumulates
the upper bound of D²(candidate-reference)² minus reference² over the
interval endpoints. A wide fallback uses its exact original output.
The offline optimum exhausts the possible payloads by dynamic programming
and uses the actual rounded costs under the same menu and final tolerance.

| Path | Total bytes at 1/128 | Violations /896 | Total bytes at 1/256 | Violations /896 |
|---|---:|---:|---:|---:|
| Fixed exact BF16 | 2,064,384 | 0 | 2,064,384 | 0 |
| Original real range rule | 1,095,502 | 0 | 1,309,578 | 22 |
| Separate numerator and denominator intervals | 1,147,350 | 0 | 1,410,192 | 0 |
| Joint interval | 1,147,160 | 0 | 1,410,444 | 0 |
| Joint and charged residual summaries | 1,199,262 | 0 | 1,445,990 | 0 |
| Prefix using exact finite errors | 984,428 | 0 | 1,184,840 | 0 |
| Offline exact minimum | 958,908 | 0 | 1,056,350 | 0 |

The charged summary never wins against the archived range baseline at
1/128, and improves payload for five rows at 1/256. The plain joint
interval is tighter per candidate, but the greedy controller may consume
the newly available credit before a more profitable later choice. At
1/256 the separate interval has a smaller total payload by 252 B.
The one case at 1/256 where the offline exact minimum exceeds the archived
real range baseline is possible because the two arithmetic contracts
differ. The strict comparison is against the finite target.

A narrow record cannot be discarded irreversibly on a speculative
assumption about skip arrival if the finite certificate needs that skip.
The replay assumes skip visibility at the decision boundary. Collecting
the signed summary does not require the skip, but recovering on rejection
requires the original or another supported route. Metadata bytes are
charged in the table. Extra interval arithmetic, transport latency,
guaranteed buffer service and task quality remain unmeasured.
Do not claim an accelerator speedup. At the strict tolerance, changing
the allocation order with full information offers 128,490 B relative to
exact prefix selection, a larger opportunity here than tightening
the cell-only interval.

## Verification

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50304843768)
checks exact codebook ties on small signed lattices, coverage of the
actual point by each narrowed interval, validity of joint bounds,
and agreement of each lane-panel menu with the parent finite evaluator.
The code-only run was [also executed](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50304538160).
Earlier runs caught a syntax error and an invalid lower endpoint in a
lattice test. The complete result capsule is bound by the hosted log.
Run this directory's replay.py with PYTHONPATH=scripts and --output from
the experiment checkout. Source archives and their SHA256 checks are
reused through audit_sana_gated_carrier.native_rows.
