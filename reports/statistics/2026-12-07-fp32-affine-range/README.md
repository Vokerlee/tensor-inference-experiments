# FP32 affine source preparation: twelve pinned receivers

All12 cases preserve ordinary/folded A8/A9 reference and FP32 range variants.
The48 original outputs byte-match existing CUDA controls. Preserve changed
codes/centers, scale-ULP histograms, HIGH degrees, source/output errors and work.
FP32 range arithmetic uses explicit rounded reciprocal/multiplication; this
is not equivalent to an arbitrary approximate reciprocal or flush-to-zero path.

Only firstN128 local receiving quality is tested here. Observer circuitry,
packing, memory ports, chip timing and energy are not implemented or measured.
No tensor/checkpoint payloads. Verify both compressed JSON attachments with
`scripts/archive_statistics.py --verify --output` and this directory.
