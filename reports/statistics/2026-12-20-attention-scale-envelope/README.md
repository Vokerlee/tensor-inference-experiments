# A one-pass P/V error bound before the packet scale is known

The [ingress deadline replay](../2026-12-20-attention-ingress-deadline/README.md)
leaves two modeled ticks between the one-pass lane service and
the decision boundary. Waiting for the exact packet scale and
then rereading its operands misses that boundary at native ingress
throughput. This replay keeps the same surviving two-row packet
recipe, tolerance and exact BF16 refusal. It tests a certificate
that can process each value while the packet maximum is unknown.

## Frozen envelope

Probability values are nonnegative and capped at one. Use the
E4M3FN scale associated with that public cap to evaluate each
incoming BF16 word once. All scales allowed by the actual packet
maximum are this scale or finer powers of two. When the input is
in the normal range of the cap scale, its decoded rounded value
agrees for these scales. The same holds when the rounding error
at the cap scale is zero. Below the normal range the interval is
symmetric with radius equal to the magnitude of the cap-scale
rounding error. The finer grids cannot increase that distance.
Compare with the more expensive control that enumerates decoded
residuals for every scale still possible from the running maximum
and the declared cap. The replay verifies interval membership
lane by lane for that finite control.

For each packet, accumulate signed residual lower and upper
sums and an upper bound on the sum of residual squares.
Use the minimum absolute signed sum for the centered variance
upper bound, and the maximum absolute signed sum for the value
mean term. The compiled V descriptors and conservative probability
mass budget are the same as in the ingress comparison. No future
probability participates in a lane's update. A cap violation
forces the exact fallback. A dyadic cap sweep is diagnostic.
The selected implementation uses the universal probability
cap of one and makes no narrower assumption about the head.

The compact implementation rounds the signed sums outward and
the squared contribution upward. The probability mass rounds
down and the accumulated packet bound rounds up. Use fixed
dyadic grids with probability and squared-residual resolutions
of 2^-24 and 2^-44, plus an upward bound grid scaled from the
available head-wide V maximum. There are five 24-bit counters
per row. Overflow forces refusal, with intermediate signed
accumulations checked as well as the final totals.

## Results

| Pair or control | Known-scale bound on distinct row | All-scale interval bound | One-cap envelope | Compact envelope outcome |
| --- | ---: | ---: | ---: | --- |
| Accept case 18 | 97.59% | 97.73% | 97.92% | Accept |
| Refuse case 21 | 110.45% | 110.83% | 111.08% | Refuse |
| Independent head, first tested row | 303.25% | 304.93% | 305.74% | Refuse |
| Independent head, second tested row | 260.43% | 261.52% | 262.22% | Refuse |

Percentages use each row's conservative budget. The known-scale
certificate also rejects the independent head. The accepted
distinct row has 86 ambiguous values among 901 direct values.
The common row has none, despite as many as 15 candidates on
one packet during arrival. The rejected distinct row has 106
ambiguous values. The one-cap bound therefore preserves the
decision without one bank of accumulators per possible scale.
It gives no positive acceptance transfer to the second head.

The wide integer implementation occupies 72 B when densely
packed for the sampled states, exceeding the 44 B left in the
source arena. The compact counters occupy 30 B for both rows.
The same numerical accept/refuse pair survives the rounding,
and case 21 also raises an overflow flag. The 30 B account
covers those persistent counters only. It leaves out cap flags,
pipeline and packet-rollover registers and the implementation
of the final square root and comparison.

At 64 values per tick, integrating the lane update with ingress
would leave the observed final service tick at 34. One or two
extra ticks fit the matching static-refusal contract. Three do
not. These are explicit timing scenarios. The executable evidence
establishes finite arithmetic correctness on these captures and
a storage size for the counters. It leaves placement of V
metadata, concurrent packet finalization and achievable lane
service open. The next implementation check must price those
pieces before claiming a protected speedup.

Run `python3 scripts/verify_attention_scale_envelope.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50625829891)
produced [result.json](result.json) from
`snapshot/attention-scale-envelope-20261220`.
