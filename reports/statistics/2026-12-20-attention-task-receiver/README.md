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
