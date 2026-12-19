# Preserving a class vote without preserving its nearest neighbors

## Protocol

Transfer the distinction between local equality and a receiving
decision to the [complete recognition archive](../2026-11-24-attention-task/README.md).
Use the frozen 100-query discovery allocation, fixed gallery of
2,000 descriptors, and policies uniform INT8, Q4/K8/V8, Q8/K4/V8,
and balanced-rank4 QKV4. Verify all recorded classifications by
recomputing normalized scores against the entire gallery. This is
a deterministic contract check on a frozen allocation, not an
accuracy hypothesis test on the replication population.

Use the actual post-normalization descriptor displacement to give the
certificate a favorable uniform score radius. This oracle radius
requires both full descriptors and does not establish a causal
signal at the earlier precision choice. Compare three guarantees:
preserve the ordered top five, preserve the membership and the vote
including ties, or preserve the vote for any five neighbors
consistent with the score intervals. A stable rank ordering is
sufficient, but other orders can give the same label. The vote
certificate permits arbitrary score ties at the selection boundary
and treats ties in winning class count adversarially.

Check the worst-vote count over a small score box by direct subset
enumeration. Then compare coverage, verified abstentions and output
violations on the preserved recognition outputs. Report any difference
between same-class and same-membership counts even when the favorable
certificate is too coarse. This experiment evaluates a receiving
contract. It does not claim that the earlier attention PV variants
generated the preserved descriptors.

## Results

All recorded classifications and ordered top-five neighbors agree
with an independent reconstruction using the complete gallery.
The vote count bound agrees with maximum competitor advantages
from direct subset enumeration in 120 small score boxes. A further
fixture has an ambiguous neighbor set and a fixed class.

| Policy | Label unchanged | Neighbor set unchanged | Set changed, label unchanged | Ordered-neighbor certificate | Vote certificate |
|---|---:|---:|---:|---:|---:|
| Uniform INT8 | 97 | 86 | 12 | 0 | 25 |
| Q4/K8/V8 | 85 | 30 | 56 | 0 | 0 |
| Q8/K4/V8 | 83 | 32 | 51 | 0 | 0 |
| Balanced rank4 QKV4 | 74 | 19 | 55 | 0 | 0 |

Neither stability of the set alone nor instability of some element
settles the task contract. For uniform INT8, query 78 has the same
five members but a different winner; the vote count is tied and the
relative order changes the tie break. Query 44 has the same
property under Q4/K8/V8. The class-level certificate nevertheless
gives 25 unconditional label decisions within its score box for
uniform INT8 where the ordered and set-based certificates return
none. All 25 match the full reference. It certifies none of the
tested four-bit cases, even with the true displacement norm
supplied as the radius. Changing the receiver contract helps, but
a single norm can still discard too much information.

The interval uses the fact that unit gallery vectors make the
absolute dot-product shift no larger than the norm of the
normalized descriptor shift. Each search treats score intervals
independently, so some score changes in this abstraction do not
come from a single descriptor perturbation. Arithmetic checks use
float64 and a (10^{-12}) padding on the measured radius; this
is a numerical audit rather than an implementation of directed
rounding in a device. All archived wide scores are checked
against their candidate-centered intervals independently.
To reach an earlier precision decision one would need a certified
radius or directional bound from before the end of inference.
Full dual descriptors in this experiment would be an expensive
late observer. The task data are archival and used previously;
the results do not alter the replication accuracy conclusions or
justify a new deployment.

## Reproduction

Run `python3 scripts/compare_attention_task_receiver.py` from the repository root
with the repository-pinned NumPy. [result.json](result.json) records
all four policies and 100 queries.
[Hosted run 50541880398](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50541880398)
uses [source d00d1f41](https://github.com/Vokerlee/tensor-inference-experiments/tree/d00d1f41929464aa00b287398ac7d5750130c310).
