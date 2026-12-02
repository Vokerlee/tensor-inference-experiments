# Capturing executed 3D convolution regions

`convolution_regions.sample` separates deterministic sampling from a particular
model wrapper. It records actual Conv3d call geometry and mathematical MACs.
For dense stride-one/dilation-one 3×3×3 operations with numeric zero padding,
it captures complete output regions and their corresponding padded inputs.
The default output tile is 2×4×4, requiring a 4×6×6 input region.

The input must be the argument actually received by the inner convolution.
A parent's temporal padding, cache concatenation or other preparation is already
present. The sampler adds only the convolution module's declared padding.
It neither fabricates future frames nor infers causal behavior from a shape.

Region indices are evenly spaced in the complete output grid and rounded using
exact integer nearest-even arithmetic. Incomplete temporal/spatial tails and
unsupported calls remain explicit in the geometry; they are not silently
counted as accelerated or representative samples. Original native output regions
are saved alongside source patches and positions. Optional weight omission lets
a model wrapper bind unchanged weights to an earlier capture by hash.

BF16, FP16 and FP32 values are stored as lossless FP32 views of those formats.
FP64 arguments are rejected rather than silently truncated. Dense MACs describe
executed mathematical work, not physical array requests, memory transfers,
latency or energy. A small deterministic sample is not a task-quality dataset.
