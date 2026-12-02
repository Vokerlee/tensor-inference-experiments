# Spatial and full 3D Winograd issue ledgers

`video_winograd_mapping.py` compares packed implicit convolution, spatial F2/F4
and full 3D F2 for eligible executed convolution calls. It takes exact output
shapes from pinned decoder profiles, including repeated causal chunk calls.

For dense stride-one 3×3×3, spatial F2 transforms each spatial window and keeps
three temporal taps in the K reduction. Full3D F2 uses 64 planes and a reduction
of C. Its output tiles contain 2×2×2 positions. Each call is rounded separately:
two one-frame chunks cannot silently share a two-frame output tile.

Low C can reverse the logical multiplication advantage because of K padding.
For one 2×2×2 output block, C16 and K256 require 16 packed-direct partial
vectors, 32 spatial-F2 vectors or 64 full 3D-F2 vectors. At C512 they require
432,192 and 128 respectively. The same issue count is not the same energy:
transforms, encoded widths, scale metadata, weights, ports, retention and
output traffic still need accounting. F4 numerical conditioning is separate.

The ledger reports useful transformed weights and padded physical weight
values; neither is the number of weight reloads. K128 and K256 are geometry
comparisons, not claims about supported arithmetic or free format conversion.
Depthwise, strided and dilated calls are excluded. This is a conditional
mapping comparison, not a newly proposed 3D convolution algorithm.

## Exact multidimensional descriptors

`tensor_filter_forms.py` composes established integer bilinear descriptors
with explicit output denominators. Axis order is C-order flattening. For
example, `tensor_product(axis_f2(), lift_spatial(sfc4_46()))` describes
2×4×4 outputs from a4×6×6 source and3×3×3 kernel using184real product
planes. Three F(2,3) axes use64planes for2×2×2outputs. These are tensor-product
constructions, not new convolution identities.

`verify()` checks every input/kernel/output basis coefficient in signed
INT64 and rejects a conservative overflow bound. It does not validate
quantization, GPU reduction order, live source availability or buffer ports.
Changing a descriptor's denominator placement can change floating-point
execution even when the real-valued identity is unchanged. Check numerical
outputs separately. Existing fixed-K/N padding, transformed-weight storage
and result-memory constraints continue to apply.
