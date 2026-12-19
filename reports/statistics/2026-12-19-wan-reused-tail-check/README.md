# Reusing observed projections at the Wan tail decision

## Decision and predictions fixed before the replay

The [archived signed-join test](../2026-12-18-wan-partial-receiver/README.md)
prices an external shadow engine and a serialized, batched descriptor.
Check whether forwarding already computed projections to the receiver
removes its negative result. Freeze the same archived error tolerance
and rank menu. Remove descriptor traffic and charge zero extra ticks
for comparison, granting that accepted narrow results need no repeated
matrix work. First identify what any exact projection path would need
to finish computing for each legal admission. Use equality of received
outputs and source-compatible certificates, not hidden norms from an
oracle, to decide what is admissible.

Compare against the best fixed wide calendar offered by the original
ordering or by the same prefix-first issue order as the candidate.
Both routes get the same final vector service. For a full-column
observer compare serial reuse of the existing array and an optimistic
second array with independent ports and complete forwarding. Expect
the full-column gate to finish no earlier than the same-prefix wide
route on the optimistic interface, and proper ranks to lack a safe
admission with the archived certificate. The tested schedule freezes
the original common prefix and legal tail fragment order. Earlier
observations, different bounds and other partial schedules remain
separate hypotheses.

Numerically compare the native captured cases and the constructed
witnesses separately. A fixed format may exploit a common eligible
set. Also report the oracle that knows full eligibility at prefix
completion, with wide fallback still retained, to distinguish a lack
of useful opportunity from a late observation.

## Results

No proper observed subset in the archived menu certifies either lowering.
At full width, the certificate agrees with the exact comparison in all
14 archived and constructed cases for each tested prefix and lowering.
Thus eliminating descriptor traffic alone leaves the gate waiting for
both complete projections. With one array the exact merge of the two
frozen issue streams pays for every wide and narrow fragment. Even a
second independent array cannot forward both results before the wide
stream ends. This rules out a local latency win for this particular
complete-output observer, including the optimistic zero-cost gate.

| Packet prefix | Best fixed BF16 | FP8 if admitted before the tail | Full reuse, one array | Full reuse, independent arrays | Native passes, direct / Winograd |
|---:|---:|---:|---:|---:|---:|
| 7 | 149 | 137 | 161 | 149 | 9/12 / 11/12 |
| 8 | 155 | 149 | 161 | 155 | 12/12 / 11/12 |

Both narrow lowerings have the same finish time on these calendars.
At prefix eight, preselected direct FP8 passes all 12 captured regions
and both constructed alternatives and takes 149 ticks. It ties the
prefix-seven BF16 plan. This is the best fixed eligible packet plan
in the tested menu on these inputs. At prefix seven, the preselected
direct and Winograd paths take 137 ticks and at least one captured input
rules each out as a fixed policy. With its advance knowledge the
Winograd oracle saves 132 summed ticks over those twelve inputs.
This is the remaining decision opportunity. Full output forwarding
cannot realize it. The fallback tail reserves up to 4,096 B of source
for the prefix-seven decision. Separate data paths also need to preserve
weight and receiver service. Their price is omitted in the optimistic
bound.

Frame-order ingress changes the comparator. The original fixed wide
calendar takes 113 ticks. The same-prefix fixed wide times are 121
and 117, even before adding observation. The result still supports
checking the producer order when comparing an observation mechanism.
This test does not bound a guard based on different sufficient
information, a different schedule, or downstream bandwidth savings
after the receiver. Reopen this branch only if a candidate can certify
some prefix-seven admissions without computing the full wide tail
or if the objective changes to a measured downstream bottleneck.

## Reproduction

Run `python3 scripts/compare_wan_reused_tail.py` from the repository root.
[result.json](result.json) contains the captured versus constructed
counts and all eight calendars. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50538026257)
uses [source 2637fffd](https://github.com/Vokerlee/tensor-inference-experiments/tree/2637fffd1c6aa60595ca4c7bf2a47fd0d5ac5871).
