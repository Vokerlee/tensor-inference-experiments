# Packet-conditioned centered prefixes and constant operands

The [fixed-alphabet INT8 continuation audit](../2026-12-18-reusable-int8-prefix)
showed a worst-case tradeoff between exact zero preservation
and prefix error. This experiment permits a small descriptor
per K256 packet. It also checks which apparent zero or
constant digit opportunities remain after using an equivalent
direct INT8 gate as a control.

## A centered codebook for the occupied cells

For prefix width $b$ and stride $2^{8-b}$, the nearest centered
quotients can occupy $2^b+1$ slots. The two extreme quotients
share a prefix code when only one is required. If both extremes
are present, an unoccupied interior slot can encode the extra
extreme. When every slot is needed, the packet uses the earlier
zero-preserving sign-centered format. The extreme representatives
are clipped to the symmetric INT8 endpoints so both digit
operands fit signed INT8. Their sum recovers each original
code exactly. On an eligible packet the largest prefix error
is at most half the stride, and the zero code remains zero.
This statement uses the packet descriptor. It is a different
alphabet on different packets.

At 5+3, the interior alias covers all observed packets in both
LTX lowering traces. At 4+4 it reduces the number of spatial
Winograd fallbacks from 4,166 to 673 out of 48,640. The 5+3
alias requires 18 interior remaps out of 104,320 direct
packets and 1,757 out of 48,640 spatial Winograd packets.
The source producer can compute the descriptor from the
occupied centered quotient slots. This audit prices the bits.
It does not establish an array-ready latency for producing them.

## Counts under equivalent gates

For a constant source packet with value $c$, a prepared weight
sum $S$ supplies the exact integer result $cS$. The midrise
head can also have zero physical digits while its decoded
offset contributes $(s/2)S$. The latter case still needs a
vector contribution. The numerical checker substitutes constant
products this way and joins both digit partials at the same
INT32 boundary before FP32 scaling and reduction.

The LTX archives supply encoded activations and RHS nonzero
flags. They contain 13,960 wholly zero direct packets and
zero in the observed spatial Winograd trace. For these traces,
no nonconstant wider packet has exactly one varying digit
and one constant digit. Canonicalizing a wholly zero wide
packet restores the original direct zero skips. For every
tested split it still takes 586,440 nonzero products in the
direct lowering against 293,220 with the direct wide gate,
and 327,680 against 163,840 for spatial Winograd. These are
RHS-flag-weighted opportunities, not array timing. Constant
replacement does not improve the issue counts in these
particular traces. The separate captured GEMM and Wan checks
verify exact replacement using their available weights.

The constant-aware source model reserves a two-byte original
scale for each packet, two status bits for each field, and
one byte for a nonzero constant instead of its full vector.
It charges the alias descriptors separately. The direct wider
route uses one field with the same status convention. Since
both digits vary whenever the original packet varies in these
traces, the split brings no variable-payload saving. Any
traffic difference comes from descriptors and synthesized
constant fields.

## Descriptor layout and stream size

The per-packet layout reserves two tag bits and adds an index
for an interior remap. A one-bit code for a fixed default
endpoint costs 6.197 bits per direct packet at 5+3, since that
endpoint is uncommon in this trace. A group of up to 32 packet
descriptors can choose the default using one shared bit. Then
`0` denotes that endpoint, `10` the other endpoint, `110` a
fallback, and `111` plus the slot index an interior remap.

| LTX trace at 5+3 | Per-packet descriptor bits per packet | Grouped descriptor bits per packet | Grouped split stream (B) | Direct wider stream (B) |
| --- | ---: | ---: | ---: | ---: |
| Implicit im2col | 2.001 | 1.159 | 23,408,081 | 23,366,880 |
| Spatial Winograd | 2.181 | 1.601 | 12,583,313 | 12,561,280 |

The shared default depends on the group descriptors. It is
available after gathering them, so the bit savings alone
provide no latency or storage credit. The table prices source
streams for each route with full recovery. Comparing stream
sizes between routes also requires the remaining hardware and
output-quality accounting from the
[matched service replay](../2026-12-18-ltx-streamed-inverse-service).

## Numerical replay with one selected suffix

For the fixed decoded-weight N128 GEMM the 6+2 result was
compared at the RMSNorm boundary, with relative tolerance
$1/1024$. One suffix is selected by the weighted reduction in
squared source error. Each of the 24 pairs must pass on both
rows. This target matches the fixed decoded-weight control.
The error excludes the difference between decoded and original
learned weights.

| Codec | Prefix passes (rows / pairs) | After one suffix (rows / pairs) |
| --- | ---: | ---: |
| Midrise | 36 / 14 | 46 / 22 |
| Sign-centered | 17 / 6 | 35 / 14 |
| Endpoint | 41 / 18 | 48 / 24 |
| Interior alias | 41 / 18 | 48 / 24 |

The spectral test certifies zero cases at this target. The
realized improvement is evidence of a better candidate in
this sample. An admissible early stopping policy would need
a sufficient observation at its decision time. In the 6+2
matched Wan replay at $1/16$, one of three pairs passed with
one suffix on each lowering under the alias codec. The same
spectral test certified none. These are sample-level results
at a diagnostic normalization boundary.

## Evidence

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50221068793)
passed 99 controls and 720 row, width and codec combinations.
It checked exact full reconstruction across 110,592 FP32
output words. The 40 archive records cover 20 LTX calls in
each lowering. The [manifest](index.json) records 108 frozen
input and source objects, the evidence capsule and four
hosted logs. The four runs agree on the previously reported
fields other than the control count, which increased by
three for the grouped grammar. No device energy, device
latency or model task quality was measured here.
