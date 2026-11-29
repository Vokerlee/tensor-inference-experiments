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
