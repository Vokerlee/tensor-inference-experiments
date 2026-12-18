# Causal precision credit at a common convolution return

Implicit im2col and Winograd with a local inverse deliver the same
kind of spatial channel panel to the same unweighted RMSNorm
receiver. This comparison uses the first and last captured regions
of each of 20 LTX conv1 calls, counting a single region once. There
are 35 paired regions and 3,520 N128 spatial vectors per lowering.
Both computational paths use the archived INT8 products. The
uncoded spatial values reproduce the preceding FP32-return error
records. The higher-precision reference uses binary64 spatial
convolution followed by the same RMSNorm. Timestep modulation is
outside the cut.

## One causal rule after either lowering

Each position has a disjoint sequence of channel panels. Before
choosing a codec, the adaptive producer estimates a lower bound
on the panel's squared reference norm and an upper bound on the
squared error of each candidate. The same candidate menu contains
INT8, INT10, INT12, BF16 and exact FP32.

For additional relative output tolerance `1/k`, the producer adds
the norm bound to its running credit and charges the chosen squared
error bound multiplied by `(k+1)^2`. It chooses the smallest
message whose charge fits and stores the nonnegative credit
rounded down. Orthogonality of the channel panels gives a sufficient
relative input bound. The regularized RMSNorm unit-vector identity
then gives the requested additional output bound. The local
control resets the credit every panel. The shared policy preserves
one 4 B state per spatial position and never spends unobserved
future signal. The proof covers extra error against the uncoded
finite path.

Range bounds use a shared peak for each panel. Exponent bins improve
the estimate by allowing a smaller error limit on low-magnitude
lanes. Exact candidate residuals are a stronger, more expensive
observation. The service replay assigns these alternatives one,
two and five observation ticks per vector, respectively, plus
the existing format-dependent encoder and decoder charges. Each
adaptive vector carries one format byte. The shared policy reserves
128 B for the 32 spatial credits outside the individual records,
within the same producer capacity. The receiver RMSNorm staging is
a separate reservation common to both policies.

## Smaller messages, capacity threshold and numerical eligibility

At incremental tolerance 1/128, the range-bound shared policy
changes 258 vector decisions on each lowering. Its return
traffic falls from 599,712 to 591,456 B for direct and from
599,744 to 591,488 B for Winograd across the 35 pairs. At 1/256
the respective savings are 42,780 and 42,748 B. These counts
include format tags. With a 128 B/tick link, the 131 B INT8 and
163 B INT10 messages both occupy two ticks. The byte saving can
fall within the same service interval.

For LTX call 1 at 128 B/tick and incremental tolerance 1/128,
spatial Winograd has the following range-bound timings:

| Producer capacity | Local batch / ticks | Shared batch / ticks | Shared prepared RHS |
| ---: | ---: | ---: | ---: |
| 36,864 B | 8 / 29,486 | 4 / 41,784 | 102,236,160 B |
| 36,991 B | 8 / 29,486 | 4 / 41,784 | 102,236,160 B |
| 36,992 B | 8 / 29,486 | 8 / 29,486 | 51,118,080 B |

Eight streamed Winograd records occupy 36,864 B. The 128 B
ledger changes the largest legal batch at this capacity. Through
the same call, implicit im2col keeps batch eight and 40,118
ticks in all three profiles, with 28,753,920 B of prepared
RHS traffic. The capacity change therefore reverses the preferred
lowering under the shared policy. Both paths meet the measured
full-cut tolerance in this call. At restored capacity and
192 B/tick, the spatial range-bound shared policy is faster
in 14 of 35 regions and ties in the other 21 at 1/128, with
mean completion moving from 7,264.26 to 7,262.60 ticks.

The local and shared range-based direct policies both meet
the full-cut 1/128 threshold in all 35 regions. The corresponding
Winograd counts fall from 23 to 20, while the uncoded Winograd
path meets it in 27. The direct exact-observation policies also
lose full-cut eligibility, from 30 to 27, despite granting a
valid incremental certificate. A tighter observation can spend
more of the local allowance. Neither pooling nor a more precise
observation improves full-cut accuracy by itself. A guarantee
relative to the common reference also requires a certified
upstream error budget. The archive reports these obligations
separately. A fixed direct INT12 return meets 1/128 on all 35
regions with 682,880 B and averages 9,816.43 ticks in the
36 KiB, 128 B/tick profile, compared with 9,817.43 for the
range-based direct policies.

## Reproducibility

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50212990816)
applies 39 directed format and credit controls, checks every
incremental decision at both tolerances, and replays 1,400
capacity and link scenarios across the 70 cut/region cases.
The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50212678034)
agrees on all numerical cases and 420 overlapping scenarios.
The [manifest](index.json) binds 94 source and capture objects
and preserves both logs. All timings and port rates are modeled.
The experiment uses archived layer regions and provides no
device energy, device timing or end-task measurement.
