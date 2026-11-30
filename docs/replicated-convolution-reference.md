# Nearest2 followed by 3x3 convolution: a nine-plane reference

For a one-axis window `[a,b,b,c]`, three products suffice:
`p0=(a-b)*g0`, `p1=b*(g0+g1+g2)`, `p2=(b-c)*g2`.
The outputs are `p0+p1` and `p1-p2`. Nesting both axes produces a transform
on a 3x3 original-source window, nine prepared weight planes and a 2x2 output.
All surrounding fixed transforms use additions. The oracle avoids materializing
the nearest-neighbor expansion but does materialize its original neighborhoods.

This is a specialization of known filtering algebra. Standard F2 with exact
structural-plane elision also needs nine planes; compare against that baseline.
An implicit/fused nearest path also avoids expanded storage. Neither property
is a new saving established by this reference.

`replicated_convolution_reference.convolution` is an FP64/FP32 mathematical
oracle. It does not implement a quantized source format or target timing.
Independent integer-valued tests match direct convolution exactly; arbitrary
floating reductions have a stated tolerance. New finite accumulation orders
still need separate numerical validation.

`issue_counts` compares the nine-plane form with four phase-dependent 2x2
convolutions and dense F2, using physical K128/K256 and N128. For C128/O512,
phase folding requires 64 vectors at K128 and 32 at K256; the nine-plane form
requires 36 in either case. Precision can therefore reverse the preferred
mapping even when its mathematical MAC comparison is unchanged. Output tails,
different phase patches, weights, scales, transforms, memory scheduling and
quality prevent reading these counts as energy or measured speed.
