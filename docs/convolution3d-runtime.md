# Encoded 3D convolution controls

`convolution3d_runtime.py` separates weight preparation, current-source lowering
and quantization, receiving matrix products, and inverse transformation. It
operates on complete 2×4×4 output regions from dense stride-one 3×3×3 filters.
Inputs are `[regions,C,4,6,6]` patches; results are FP32
`[regions,N,2,4,4]`, before bias or output-format conversion.

| Method | Product planes | Logical rows per common region | Reduction per plane |
|---|---:|---:|---:|
| `direct-im2col` | 1 | 32 | 27C |
| `spatial-f2` | 16 | 8 | 3C |
| `spatial-sfc46` | 46 | 2 | 3C |
| `full-3d-f2` | 64 | 4 | C |
| `temporal-f2-spatial-sfc46` | 184 | 1 | C |

Spatial methods concatenate three temporal taps into the reduction dimension.
Spatial F2 uses four 2×2 subtiles for each output frame. Full 3D F2 uses four
2×2×2 subtiles per common region. Temporal F2 combined with spatial SFC46
produces the common region directly. These are established filtering methods,
not new convolution identities or validated adaptive selection policies.

```python
from convolution3d_runtime import encode_source, inverse, multiply, prepare
from winograd_streaming import use_product_backend

plan = prepare(weight, "spatial-sfc46")  # [N,C,3,3,3], prepared once
source = encode_source(patches, plan)   # live group ranges, no activation calibration
with use_product_backend("engine", library):
    products, work = multiply(source, plan)
result = inverse(products, plan, source.regions)
```

The shared established INT8 encoder uses one FP32 linear scale per source
K256 group, and one scale per weight K256/output channel. K padding is explicit.
Source values are quantized at runtime; weight-only transforms/codes are reusable.
FP64 scale containment and FP32 quantization are numerical controls, not a cheap
hardware observer implementation. Finite FP32/FP16/BF16 inference-only inputs are
supported; training through quantization is outside the contract.

The default product backend is the existing Torch oracle. Selecting `engine`
uses the generic C++/CUDA BF16 GEMM on integer-valued operands, with FP32 results.
Every bounded INT8 K256 dot is exactly representable in FP32 before scale
application. This does not implement a packed INT8 reader or establish an
existing INT8 mode on a particular accelerator. Transform matmuls/einsums are
also numerical oracles; constant-coefficient shift/add implementations and
VPU costs require separate treatment.

`graph="default"` retains each method's original inverse graph, including the
separable spatial-F2 inverse. The temporal hybrid additionally supports
`graph="temporal-factorized"`, reusing the same receiving products with a
spatial inverse followed by the temporal inverse. Changed floating-point
association must be measured; real-valued identity does not imply byte equality.

Activity flags report **conditional** zero-gated K256/N128 windows. Actual
receiving execution follows the chosen backend and any explicit outer row-elision
context. Array code/scale/flag payloads, dense issue counts and the one-context
32768-byte RHS geometry do not measure SRAM transfers, clock cycles or energy.
Narrow N tails still occupy a physical N128 interface in that geometry model.

This implementation materializes inputs, transformed sources, prepared weights
and products. It neither constructs a bounded SRAM schedule nor restricts a
streamed row count to128 or a power of two. Complete-region sampling omits
incomplete temporal/spatial tails; a model adapter needs explicit tail handling.
It must also account for other tensor consumers and the complete inference path.
