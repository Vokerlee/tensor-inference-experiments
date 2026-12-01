# Weak capped transform-correction screen: vtest

Preserve all512 sampled rows, complete masks,36 exact-output witnesses and the CPU screen log. Activation samples come from unchanged native Wan inference; this is not a changed full-model trajectory. The strong exact comparator is the factor/five/direct minimum on identical A8 source and W7 weight codes.

Clip transformed input planes to INT8, then correct a capped number of exceptional coordinates by scalar-times-weight-row operations. No additional matrix multiplication decides or implements the deployed correction. Source exponent span, original/transformed weight ranges and a total cap of at most8 ensure the stated FP32 integer-exact contract. Offline witness GEMMs serve validation only.

At cap4 in tap-major order, the sampled baseline is223,167 input vectors and the saving is2,677 (1.1996%). This modest incremental work saving is before cold-weight setup, controller and physical SRAM costs. The row guard charges256 bytes per saved input vector against128 bytes per gathered physical weight row plus4 bytes per exceptional record. These are illustrative interface capacities, not measured energy. A five-only cold group additionally needs two full transformed weight planes; no cold-weight win is established.

An independent NumPy audit rebuilds BF16 rounding, source/weight POT scales, every selection mask and all counters from pinned checkpoint weights and archived native samples. Each witness is matched to its declared source row and weight column and checked against independent INT64 convolution. All512 rows and36 witnesses pass.

Reproduce with scripts/report_bounded_temporal_correction.py --archive <this-directory> --capture-archive <matching-native-capture-archive> --output <new-directory>. Checkpoint weights must already be cached; no download occurs. This is preserved as a weak conditional result, not a new sparse decomposition, task-quality result or energy improvement.
