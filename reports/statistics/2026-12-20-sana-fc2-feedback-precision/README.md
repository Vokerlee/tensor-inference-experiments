# Narrow feedback on the captured SANA FC2 branch

The [SANA cohort-to-QKV replay](../2026-12-20-sana-cohort-qkv-release/README.md)
compared a 512-row schedule with two saved feedback words
and exact alternatives. The
[ConvNeXt and Wan format comparison](../2026-12-20-grn-fc2-feedback-precision/README.md)
pointed to FP16, but used different contractions. This check
reconstructs the SANA matrix operands at the actual 2,880-input
cut, which has 23 physical K128 blocks including the short tail.

## Byte-checked operands and receiver

Use both archived denoising stages for blocks 0 and 14,
16 rows per block and stage. Fetch only the corresponding
two BF16 projection tensors from the pinned
[SANA-Sprint checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers).
Each request must be served as its exact bounded byte range,
or the replay terminates. The two tensor payloads total
13,271,040 B. The script validates the pinned file's LFS
metadata and compares the SHA-256 of each converted FP32
tensor against the captured weight identity. No model is
loaded and no tensor bytes are archived with the results.

Keep the captured input, skip and gate unchanged. Reconstruct
the matrix accumulation in ascending order using an FP64
product and addition followed by FP32 rounding for every K
term. Apply the same BF16 cast, rounded gate product, and
rounded residual addition used by the earlier skip audit.
The largest relative difference between this wide reference
and the archive's residual is 0.000091. The wide reference
agrees bitwise with interrupted FP32 storage in the declared
recurrence. It does not claim bitwise identity with the
original GPU's internal reduction order.

Record relative errors at the BF16 residual and after a
non-affine centered normalization with epsilon 1e-6. The
latter isolates how a downstream normalization can alter
the error. It does not reproduce the next block's
modulation or QKV values. Check the original two-write
K8/K16 schedule, a single K8 save, the later K12/K20 pair
and saves at intervals of four K blocks. Compare fixed
BF16, FP16 and panel-scaled INT8 feedback with FP32 state.

## Results

Each entry gives the maximum relative error over 64 rows
after residual addition, followed by normalized output error.

| Feedback boundaries | BF16 | FP16 | INT8 |
| --- | ---: | ---: | ---: |
| 8 | 0.0845% / 0.0844% | 0.0692% / 0.0690% | 0.6177% / 0.3612% |
| 8 and 16 | 0.2893% / 0.2838% | 0.0695% / 0.0693% | 0.6518% / 0.4695% |
| 12 and 20 | 0.1641% / 0.1574% | 0.2834% / 0.2779% | 0.6375% / 0.4625% |
| Every 4 blocks | 0.1905% / 0.1766% | 0.0757% / 0.0756% | 0.6569% / 0.6048% |

All three formats satisfy the local 1/128 controls on these
rows. BF16 and FP16 also satisfy 1/256. At K8/K16, INT8
fails 1/256 on ten residual rows and four normalized rows.
None of the FP16 writes overflows. At K8/K16 the median
residual errors for FP16 and BF16 are 0.0178% and 0.0590%,
with the same 256-byte payload per N128 vector. The relative
ranking at the later pair depends on the metric.
These results verify local accuracy for the sampled SANA
rows and the scheduled boundary. They do not prove accuracy
for arbitrary inputs, the other blocks, or final images.

## Reproduction

Run `python3 scripts/sana_fc2_feedback_precision.py --output /tmp/sana-fc2-feedback.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50578781739)
produced the [result](result.json) from
`snapshot/sana-fc2-feedback-precision-20261220`.
