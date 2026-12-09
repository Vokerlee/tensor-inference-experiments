# Can a range summary precede the final normalization multiplier?

This constructed experiment asks a bounded question: when centered values are
already available but the row's reciprocal standard deviation is pending, can
a small summary later select the same containing integer scale as a complete
output-maximum reduction? It does not execute a network or establish a new
hardware optimization.

## Numerical contract

For channels j = 1, ..., D, let d_j be the actual rounded centered input,
g_j the current gain, b_j the current shift, and r > 0 the eventual reciprocal
standard deviation. These are finite binary32 values. The specified output is

    y_j = RN32(RN32(RN32(d_j r) g_j) + b_j).

RN32 uses nearest-even, gradual underflow and separate operations. FMA, FTZ,
NaNs, infinities, exact operations outside max-finite, and generation of the
mean/variance/rsqrt are outside this contract. The source rows need not be
realized outputs of an actual normalization reduction. Most tests use BF16
gains/shifts; the weighted-rounding edge case uses general FP32 gains.
This is not a reproduction of AWS's compute-dtype stores or vLLM RMSNorm.

Partition channels into H current-shift bins without reordering the original
normalization reduction. For each bin retain outward FP32 bounds q^- and q^+
on g_j d_j and their indices. The bin also has shift extrema b^- and b^+.
Once r arrives, directed operations enclose the real affine values between

    r q^- + b^-  and  r q^+ + b^+.

In exact-real arithmetic, evaluating q-extremum witnesses gives lower bound L
and the interval endpoints give upper bound U with

    L <= max_j |r g_j d_j + b_j| <= U,
    U - L <= max_bin (b^+ - b^-).

This elementary interval result is not claimed new. The implemented finite
bound adds an outward rounding budget for the original operation order.
With u = 2^-24, eta = 2^-149, R >= r max|g_j d_j|,
G = max|g_j| and B = max|b_j|, the staged error bounds are

    E1 >= u R + G eta,
    E2 >= E1 + u (R + E1) + eta,
    E3 >= E2 + u (R + B + E2) + eta.

Every nonnegative calculation rounds upward; each individual round satisfies
|RN32(v) - v| <= u |v| + eta in the declared finite domain. The first
rounding error is weighted by |g_j| before the second product. Actual finite
witness outputs provide L; adding E3 to the interval bound provides U.

The monotone query is the containing symmetric INT8 power-of-two step
S(A) = 2^ceil(log2(A/127)) for A > 0, with a separate zero-row sentinel.
If S(L) = S(U), the scale equals the full-reduction scale. Otherwise the
exact-scale policy falls back. Using S(U) directly is a different conservative
policy: it avoids clipping under this model but can increase quantization
error. Equality is a useful control, not a requirement for every approximate
optimization. Exponents are mathematical integers here; tiny scales are not
claimed implementable as FP32 scales or reciprocals.

## Results and independent replay

All 2228 rows satisfy the finite enclosure. A separate auditor searches IEEE
bit patterns to reconstruct rounded operations without importing the producer.
It also verifies containing integer codes and admitted scale equality.

| Constructed family | Rows | Same-scale admission | Fallback |
| --- | ---: | ---: | ---: |
| Four-channel grid | 2187 | 2038 | 149 |
| Twelve 64-channel rows, three bin counts | 36 | 30 | 6 |
| Below a POT boundary | 1 | 1 | 0 |
| Exactly at a POT boundary | 1 | 0 | 1 |
| Exact cancellation | 1 | 0 | 1 |
| Subnormal rounding | 1 | 0 | 1 |
| Weighted-rounding case | 1 | 1 | 0 |

The producer additionally checks deterministic partition merges, 55 arithmetic
sentinels, the real-width inequality and two overflow rejections. All cases,
including fallback and zero-output cases, remain in the evidence. The generic
rounding margin can cross a scale boundary even with constant shift and an
otherwise exact real maximum. The zero-row case could use a cheaper dedicated
control; it was not patched after observing these results. These admission
counts are not a prediction for a neural workload or a quality result.

## Strong controls and the cost gate

[AWS's pinned AdaLN implementation](https://github.com/aws-neuron/vllm-omni-neuron/blob/830e5b7f60c8bcce76f5ed8b420fea2161a90382/vllm_omni_neuron/kernels/nkilib/experimental/norm/adaln_quant.py)
already normalizes, modulates, reduces and converts in SBUF before storing the
final output. Its statistics instructions do not establish that the proposed
mean-known variance-pass insertion point is exposed.
[Ascend's API](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnAdaLayerNormQuant.md)
also already fuses AdaLN and live quantization, without exposing its internal
retention schedule.
[vLLM's dynamic RMSNorm helpers](https://github.com/vllm-project/vllm/blob/bafe5cc3e803601b490ea6090c52b9b1e4e53497/csrc/quantization/fused_kernels/layernorm_utils.cuh)
provide a fused input-replay comparator; RMSNorm's algebra differs from AdaLN.
No source-level iteration count is a measured DRAM-transaction count.

For this FP32-centered prototype, a local-y baseline writes and reads 8D bytes.
A recomputation baseline instead rereads 4D centered-input bytes and repeats
3D arithmetic operations, excluding coefficient traffic. An in-place baseline
need not allocate a second full row. A register-retained baseline has zero
local replay traffic to remove. The candidate still needs the original row.

The literal summary performs 2D directed products and 2D min/max-with-index
updates. Per-row endpoint/index state is 16H bytes plus a four-byte centered
maximum; shared coefficient extrema/maxima and the channel map are additional.
Up to 2H witnesses need original arithmetic and fetches, followed by O(H)
directed bound work. Binning, routing, coefficient accesses, overflow tests,
fallback and finite directed-rounding implementation must be paid. The Python
rational bin map is a mathematical reference, not a synthesized controller.
For D = 1024, H = 16, the row summary alone is 260 bytes; the alternative
local-y write/read is 8192 bytes. Comparing just those numbers omits all the
other operations and cannot establish a win. No HBM saving is guaranteed.

## Decision

The bounded primitive works under its specified arithmetic. A broadly useful
normalization acceleration or energy-saving claim is **not established**:
retained-value controls remove the assumed expensive replay, and the proposed
insertion point and additional observer cost remain target-dependent. Do not
start new model sweeps to rescue the admission rate. Revisit only with a
concrete resource-constrained schedule where the strong controls have a paid
bottleneck and the complete controller can improve it. Generic fusion,
interval bounds and monotone-query admission are already known techniques.

Evidence: [capsule and independent audit](statistics/2026-12-09-pending-normalization-range/README.md).
