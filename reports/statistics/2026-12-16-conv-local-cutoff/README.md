# Local metadata cutoffs for convolution issue

This replay uses the [finite ingress summary traces](../2026-12-16-conv-ingress-mass/README.md)
for 64 matched SANA/LTX tiles and synthetic positive and signed filters.
It uses the same four- and eight-bit streamed mass formats and the
same signed certificates for post-ReLU sum and contrast. The local
controller uses a site's proof only after its complete record and
site verification arrive. To omit a packet, all nonzero inverse
or spatial gains must have the needed certified sites, and the
earlier fused or per-coordinate rounding obligation still applies.

The baseline executes the fixed canonical or cancellation-deferred
packet order without omission. The tile policy takes a snapshot of
the **available site proofs** at first matrix dispatch. This is
stronger than the previous all-sites gate. The local policy rechecks
eligibility at each packet. It never waits for a late proof. Keeping
a packet advances the issue stream by its normal gap (g); omitting
one advances the descriptor stream by (s=1) tick and does not
occupy matrix service. A kept packet retires after latency
(lambda). Completion includes the last kept matrix result and
retirement of the final skipped descriptor. The input and Winograd
preparation times stay fixed. All policies use a separate metadata
service, with no delay charged to the unmodified matrix path.

The model compares whole-record transfer with a bit-packed FIFO
allowed to begin the next available record in the remaining bits
of a tick. Packing uses the same number of available bits each tick
and does not send records before their reductions complete.

## Verified dispatch results

A 59-bit record under the 28-bit-per-tick boundary example
on a positive-filter LTX tile yields four certified sites at
ticks 39, 42, 51 and 54 with whole-record transfer. Matrix issue
starts at 48. At latency/gap (4/4) the ordinary fused Winograd
contrast gives:

| Policy | Omitted planes | Completion tick |
| --- | ---: | ---: |
| Baseline | 0 | 112 |
| Snapshot of ready site proofs at launch | 1 | 109 |
| Local proof test, whole records | 4 | 100 |
| Snapshot at launch, packed records | 4 | 100 |

Packing moves site readiness to 30, 32, 38 and 40. Local
activation of the proofs recovers the same finish without changing
the wire contract. With the narrower whole-record service, site
readiness is 50, 54, 66 and 70 in this case. All four sites miss
the tile cutoff. With the cancellation-deferred order the local
test still omits all four planes at their later decisions and
finishes at 100. At 8 bits on the boundary wire, local testing
improves on the site snapshot for 16 of 32 positive-filter
ordinary fused contrast cases with the deferred order at (4/4).
The same 16 fall within the improvement set at the narrow wire
with all metadata initially late.

For the same positive LTX tile with the shifted contrast fixture,
direct uses a 32-tick initial acquisition. At (4/4), all sites
miss this earlier boundary under the 28-bit-per-tick whole-record
control. During normal issue, the first site's inactivity proof
allows dropping seven of its nine packets. The local schedule
finishes at 155 instead of 176 and preserves the separate
coordinate rounding contract in the model. The shifted bias is
a fixture, and the captured activations use synthetic filters.

## Scheduling certificate

For a fixed descriptor order and no deliberate waiting, the next
decision time after (i) packets and (k) omissions is
(t_0+(i-k)g+ks). At equal prefix counts, two policies therefore
see the same next cutoff. Greedy omission of every currently
certified packet maximizes the number of skipped packets at
each prefix. For (lambda=g) its retirement is also optimal.
For (lambda>g), retirements can depend on where the last kept
packet occurs. An offline optimum keeps the earliest retirement
label for each prefix and omission count. The independent
auditor verifies it by enumerating the possible last kept
packet and the reachable prefix counts.

A constructed case with ready times 0 and 4, latency 16,
issue gap 4 and omission cost 1 isolates the distinction.
Omitting the first packet immediately and then issuing the
second finishes at 17. Keeping the first and omitting the
second finishes at 16, with one omission in each schedule.
The 98,304 captured schedule settings found no such elapsed-time
gap between the local greedy policy and the exact fixed-order
no-wait optimum. The audit also checks 1,875 exhaustive
synthetic scheduler controls and 1,364 distinct arithmetic
reconstructions, sharing equal omitted subsets across settings.

The model prices a nonblocking proof path and descriptor retirement
under fixed operator and matrix schedules. It leaves out device
arithmetic conformance and a shared metadata/operand contention model.
The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49853687806)
and [archive index](index.json) bind the checkpoint, source,
proofs, and schedule records.
