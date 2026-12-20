# Does an available wide accumulator justify a narrow Wan suffix?

The [same-site comparison](../2026-12-20-wan-observer-value/README.md)
found an oracle advantage after fixing layer, temporal pair and
spatial position across two captured calls. This replay asks whether
a signed partial sum already computed on the wide path closes that
gap. It joins the same 24 directional cases to the
[earlier accumulator archive](../2026-12-17-learned-wan-receiver-admission/README.md)
by call, temporal pair and spatial position, and checks layer identity
through the capture protocol. This shares Wan inputs with both
predecessors and uses a different topology from the
[pre-write LTX study](../2026-12-20-ltx-causal-mask-observer/README.md).

The earlier member of each temporal pair stays wide. On the second
member, one full packet comprises two wide BF16 issues. The exported
observation is all 128 signed FP32 accumulators at a specified packet
boundary. Only completed wide packets enter it. The archived test
replaces their reference interval by the observed value and a
finite-roundoff enclosure. The later packets keep their source-derived
reference intervals. The format-specific residual enclosure stays
the same. One export reserves 512 B and has a modeled latency of
two or six ticks. The mask is committed before the first changed
launch. A refusal keeps the original wide path.

The paired control keeps the exact same timing, capacity, mask menu
and refusal path, and removes only the numerical information from the
export. An oracle with the true final error measures the remaining
margin in that calendar. Static compilation chooses one common mask per
site from the union of masks with archived error measurements, and pays
ordinary issue and storage service. Both archive inputs are visible to
this strong static baseline. Neither the finite oracle nor static
selection on these two inputs is a guarantee for future inputs.
The replay also checks that the two archives agree on finite errors
and reference scales for their overlapping masks.

## Result

| Exported right packets | Export latency | Format decision tick | Right packets complete at decision | Maximum narrow suffix in menu |
| ---: | ---: | ---: | ---: | ---: |
| 0 | – | 67 | 6 | 12 |
| 9 | 2 | 75 | 10 | 12 |
| 9 | 6 | 79 | 12 | 12 |
| 15 | 2 | 87 | 16 | 10 |
| 15 | 6 | 91 | 18 | 8 |
| 21 | 2 | 99 | 22 | 4 |
| 21 | 6 | 103 | 24 | 2 |

Completing a packet on the matrix path and exporting its signed
accumulator to a chooser are separate events. Substituting these
exports did not change any compared receiver bound or chosen mask.
With observation enabled everywhere, the guard used the wide fallback
on all cases at the four tested contracts. The best implemented
deployment is therefore to use the static bypass.

| Contract | Best static | Guard with bypass | Final-error oracle with bypass, 0 exported | Final-error oracle with bypass, 21 exported at 2 ticks | Final-error oracle with bypass, 21 exported at 6 ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local, 1/256 | 2,812 | 2,812 | 2,776 | 2,798 | 2,808 |
| ReLU sum, 1/256 | 2,810 | 2,810 | 2,789 | 2,801 | 2,807 |
| ReLU difference, 1/32 | 2,858 | 2,858 | 2,816 | 2,840 | 2,850 |
| All three, 1/32 | 2,858 | 2,858 | 2,816 | 2,840 | 2,850 |

Ticks sum independent cases under the model. The sum baseline
improves by two ticks over the preceding study because the union menu
includes an additional common static choice. The three-way contract
loses 34 of its 42 oracle ticks at the latest export. At site
(14, 0, 0), the local contract has a static sum of 238 ticks across
both calls. Its final-error oracle changes from 230 without a prefix
export to 238 after the 21-packet export with six ticks of latency.

The wide accumulator supplies the already executed prefix of the
reference. It gives no direct information about the signed error of
future INT8 packets. Shrinking the representation of this accumulator
would leave the tested update rule with the same numerical obstruction.
These results reject this particular certificate and export schedule.
They leave other predicates on the exact accumulator open. The
readouts are diagnostic, the export timing is modeled, and no
end-to-end quality or device latency is measured.

Run `python3 scripts/compare_wan_causal_prefix.py --output /tmp/wan-causal-prefix.json`.
[Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50619695329)
produced [result.json](result.json) from `snapshot/wan-causal-prefix-20261220`.
The first verification exposed the two encodings of the layer identity.
The final replay joins them through the hashed capture protocol.
