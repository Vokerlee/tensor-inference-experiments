# Short attention reductions: output representation and scope

Pinned DINOv3-S meta-device execution records twelve ordinary-MHA calls per
resolution. Head dimension is 64; six heads and five nonpatch tokens produce
sequence lengths 261, 1029 and 2309. No numerical weights or new images are
loaded. The 256px complete operator inventory matches the earlier profile.

| Image size | Matrix + convolution MACs | QK MACs | QK share |
|---|---:|---:|---:|
| 256² | 6,245,286,912 | 313,901,568 | 5.03% |
| 512² | 31,909,708,800 | 4,879,139,328 | 15.29% |
| 768² | 98,842,936,320 | 24,567,464,448 | 24.86% |

These are configured image sizes and arithmetic inventories, not quality or
energy measurements. AV contributes the same MAC count, but its long reduction
is a different mapping problem. Resolution changes QK-only applicability.

## Conditional port constraint

Consider a proposed K256/N128 array with 256 input bytes and 512 result bytes
per issue. Each independent reduction segment consumes `d` one-byte inputs
and emits 128 scalars of `b` bytes. Its parallel segment count obeys
`r*d <= 256` and `r*128*b <= 512`, plus the physical row partition.

For d=64, FP32 output permits only one segment; two-byte output at most two;
one-byte output at most four. The existing interface does not already provide
narrower output modes or independent taps. Weight contexts, accumulators,
quantizers, packing, routing and downstream softmax throughput must be charged.

Ideal packing across heads/query rows gives QK issue-count ratios of 2 for
two-byte output and slightly less than 4 for one-byte output. N128 tails and
the final partially filled segment group remain in the report.

## Interpretation

Under an illustrative MAC-proportional baseline-time assumption, doubling
only QK throughput yields whole-model ratios 1.026, 1.083 and 1.142. These
are not physical speed bounds: actual utilization, nonmatrix work, weight
programming and stalls change the time fractions. Narrowing a score before
softmax requires numerical and full-model quality validation.

Active MACs are unchanged. More work per issue does not establish lower
dynamic MAC energy; storage, clock/control or other savings would need to
outweigh the added hardware costs.

[SystolicAttention](https://arxiv.org/html/2507.11331v4) already keeps attention
intermediates inside a modified array. Its fused path is a required comparator:
an external intermediate-output constraint may disappear there. Generic array
partitioning and precision-dependent packing are also established techniques.
This profile identifies applicability and a conditional constraint; it claims
neither a novel attention accelerator nor an energy improvement.

[Complete profiles, source provenance and log](statistics/2026-12-04-short-reduction-port-scope/README.md).
