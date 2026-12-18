# Early residual credit at a SANA matrix-output carrier

This replay uses 896 projection rows, sixteen from each of 56 archived
SANA-Sprint calls. Each row has 1,152 channels in nine contiguous N128
panels. The [capture](../2026-12-02-sana-causal-projection-risk) supplies
the native projection output, coefficient vector from the timestep gate,
and matched skip rows. All three are bit-checked against the BF16 lattice.
The cut is the gate-and-add residual after the final GLUMBConv projection.
The internal SiLU/value product earlier in GLUMBConv is outside this cut.

The exact dyadic reference is \(\mathbf{s}+\mathbf{g}\odot\mathbf{z}\),
for skip \(\mathbf{s}\), gate \(\mathbf{g}\), and projection
\(\mathbf{z}\). The reference norm is measured at that receiver.
The raw carrier stores 256 bytes per panel. The coded options are
66 B for INT4 and 130 B for INT8 or E4M3, each including a two-byte
scale. These are storage carriers. The computation preceding that
boundary uses the archived projection output as supplied.

## Moving the gate before the codec

All codecs use a covering power-of-two scale per panel and
round-to-nearest even. The ordinary carrier encodes the pre-gate matrix
output. A dyadic alternative first shifts each input by up to four
exponents according to its gate magnitude and restores the per-channel
scale on decoding. Its descriptor is reproducible from the available
gate vector. A third option encodes the exact gated product directly.
The fallback always stores the original BF16 panel. The alternatives
use the same bit widths and common reference. A branch needing
unweighted projection outputs would have a different contract.

Format selection charges either the exact weighted reconstruction error
or a covering squared-error bound from the largest relevant codebook gap
and the gate energy. Reference credit comes from panels that are known
at the decision. In the zero-delay prefix case at 1/128, mean carrier
bytes with the range bound are 1,222.66 for the ordinary carrier,
1,334.11 for the dyadic preconditioner, and 1,286.65 for the early
gate. Both alternatives also use more bytes with exact measured
error charges and across the tested tolerances in the zero-delay
prefix profile. A gate-dependent basis can increase the controlling
shared scale relative to the bulk of the panel. This test compares the
declared covering codecs, leaving clipping and alternate grouping open.

## Credit before the skip arrives

Writing \(\mathbf{u}=\mathbf{g}\odot\mathbf{z}\), the two norms
provide a lower bound \(\big|\|\mathbf{s}\|_2-
\|\mathbf{u}\|_2\big|^2\) on the reference energy.
Given only those norms, antiparallel alignment attains it.
Round the upstream squared skip norm outward in a four-byte record.
A signed mantissa takes 16 bits. The exponent field takes the other
16 bits and reserves its high bit to distinguish an exact endpoint.
An inexact field denotes the two neighboring dyadic values. Apply
the lower-distance test to the resulting norm interval and the
known gated norm. When the exact skip panel becomes available,
increase its credit by the difference between exact and earlier
lower-bound energy. Each decision spends at most the available
cumulative credit divided by the squared tolerance denominator.

Other sidecars bound four contiguous channel groups independently,
using 16 B per panel for group energies or 32 B with group signed
sums. Signed sums distinguish the shared constant-direction
component from the hidden norm in each group. All messages are
charged in the table. The eventual skip payload, common across
the policies, is separate.

| Skip delay, panels | No early metadata | One norm | Four norms | Four norms and signed sums |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,381.21 | 1,322.08 | 1,427.83 | 1,569.73 |
| 3 | 1,640.38 | 1,420.68 | 1,522.63 | 1,659.60 |
| 9 | 2,304.00 | 1,450.62 | 1,547.44 | 1,683.14 |

Entries are mean bytes per row at the 1/128 relative bound for the
ordinary carrier with range charges. Delay nine makes the exact skip
unavailable at every format decision. The four-byte sidecar is the
lowest-byte policy in all three delay profiles. Finer summaries do not
repay their own headers here.

## Paid service and finite receiver diagnostic

The service model releases N128 panels every four ticks. It prices an
upstream sidecar reduction and its 16 B/tick path, a separate sender
gate/peak observer, delayed exact reference updates, packing, carrier
traffic and the final vector receiver. It reserves pre-pack and ready
messages and the products needed for later reference credit. The
declared budgets permit independent sender and receiver stages.
The complete comparison starts at the first modeled projection
return, including the sidecar's explicit release time. The raw
control has no observer and computes the downstream gate and addition
once each. The packed receiver decodes into the same declared two
lane passes. Configurations vary the vector and data rates, exact skip
delay and metadata release lead. This is a fixed-order model using
the range-policy choices, without device calibration.

At 64 lanes/tick, 32 B/tick carrier bandwidth, three panels of skip
delay and zero metadata lead, mean completion moves from 76 ticks raw
to 64.21 with delayed exact credit and 58.65 with the norm sidecar.
The sidecar improves 849 of 896 paired rows relative to the delayed
carrier and ties the other 47. Its joint raw/packed live peak is
1,410 B in the sampled row ensemble and the separately tracked
retained-product peak is 1,536 B. At 128 lanes/tick and 64 B/tick
with the same skip delay, every path finishes on tick 46. At
16 lanes/tick and 16 B/tick, the sender observation dominates
and the coded paths finish on tick 177 versus 160 raw.

For the ordinary carrier, a separate check evaluates the selected
formats under two BF16 RNE receiver operations, rounding the product
and then the addition. This is a declared finite receiver, not an
audit of native kernel fusion. At 1/128 no range-policy row exceeds
the limit in that separate replay. The measured-error policies can
exceed it, for example in 38 of 896 rows at the three-panel delay
with one early norm. At 1/256 the range policy itself exceeds the
finite limit in 21 rows in that profile. A real-arithmetic guarantee
on the selected carrier alone cannot justify stricter finite limits.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50204449078)
checks 47,100 carrier cases, 39,374 sidecar cases and 1,730 calendar
controls, plus 896 captured rows and 96 service configurations.
Four successful runs agree on the overlapping numerical decisions.
The [archive](index.json) binds its inputs, sources and all four run
logs. Device timing and energy, the model's task quality, and native
receiver arithmetic remain open.
