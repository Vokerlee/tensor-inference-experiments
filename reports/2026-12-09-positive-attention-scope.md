# Is SANA's linear-attention core a large matrix-interface opportunity?

This screen reuses two recorded SANA-Sprint shapes and one independently
counted pipeline profile. It separates the two linear-attention products from
Q/K/V/output projections and feed-forward channel mixing. No new inference,
weights, activations or quality experiment is involved.

## Explicit lowering

The pinned configuration has 28 layers, 36 heads and head dimension d = 32.
Let T be the tokens per image. The source appends a constant-one value channel
to compute the normalization sum with the numerator. Each head forms

    context:  (d + 1, T) × (T, d),
    readout:  (d + 1, d) × (d, T).

The total is 2 × 28 × 36 × T × d × (d + 1) MACs. This exactly matches the
saved explicit-matrix residual after subtracting Linear calls. The denominator
channel must not be silently omitted. Current source then divides by the
normalizing row plus a stabilizer; scalar/vector work is not counted here.

For a declared matrix orientation (M, K, N), issue count is

    V = M ceil(K / K_tile) ceil(N / 128).

K_tile is 128 for BF16 and 256 for the one-byte geometry. Each issue has
256 input bytes and 128 FP32 return values, irrespective of active lanes.
M streams; it is not padded to 128. Compare each product with its transposed
equivalent and select fewer issues, without claiming their finite results are
bit identical. Layout/transposition costs are excluded, making this an
optimistic geometry choice rather than an executed kernel schedule.

## Scope results

The denominator below contains the core plus all recorded Linear and dense
1×1 convolution projections. Depthwise convolution, SDPA and vector work are
excluded. Thus these are fractions of a named issue ledger, not whole-model
energy or time fractions.

| Image / tokens | Core MAC share of denoiser matrix/conv | Mode | Core issues | Dense-projection issues | Core issue share |
| --- | ---: | --- | ---: | ---: | ---: |
| 1024 px / 1024 | 0.3888% | BF16 | 524,160 | 32,934,672 | 1.5666% |
| 1024 px / 1024 | 0.3888% | One byte | 395,136 | 18,097,730 | 2.1367% |
| 256 px / 64 | 0.2387% | BF16 | 65,520 | 3,403,152 | 1.8889% |
| 256 px / 64 | 0.2387% | One byte | 65,520 | 1,875,650 | 3.3753% |

Low-bit K capacity does not halve every issue count: the d = 32 readout
already fits one contraction slice in either mode. One-byte geometry is not
a measured equal-quality INT8 implementation. Multi-head packing, fusion and
other new hardware/dataflows are outside this two-orientation comparison.

For core and dense-projection counts V_a and V_d, suppose their average energy
per issue is e_a and e_d. Under this separate abstraction, the core reaches
10% of their combined energy only when

    e_a / e_d >= V_d / (9 V_a).

At 1024 px this threshold is 6.9815 for BF16 and 5.0890 for one-byte geometry;
at 256 px it is 5.7712 and 3.1808. Other work, weight programming, actual memory
transactions, nonlinear stages and leakage are absent. These are conditional
price thresholds, not bounds on an actual chip's energy share.

## Interpretation and primary comparisons

[SANA's deployment section](https://arxiv.org/html/2410.10629v3) leaves linear
attention at full precision despite its broader W8A8 deployment description,
and already describes context/projection fusion. An unquantized component is
not automatically a large energy target or proof of a novel quantizer.
[WaveFormer](https://past.date-conference.com/proceedings-archive/2024/DATA/482_pdf_upload.pdf)
already provides trained integer linear attention with denominator protection.
[Norm×Direction](https://arxiv.org/html/2506.21137v3) discusses mapped-query norm
cancellation; changing a learned feature map is a different numerical contract.

For this checkpoint and these shapes, a generic new controller for only the
two core products has a limited issue-count opportunity. A large energy claim
would first need evidence for the exceptional per-issue costs above, or a
broader useful mechanism. This does not reject all linear attention, video
models, recurrent states or full-precision-to-integer integration. No new
quality campaign is justified by these scope counts alone.

[Complete evidence and independent replay](statistics/2026-12-09-positive-attention-scope/README.md)
retain both denominators, all orientation choices, source hashes and failures.
