# SANA projection controls through the native image decoder

The previously tested fixed projection controls now have complete 1024×1024
decoded-image comparisons. Their latent-error ranking survives decoding on the
existing teapot example. This is pixel fidelity to native generation, not a
semantic-quality acceptance, population estimate or new adaptive policy.

## Matched trajectory and native output boundary

Reuse the pinned SANA-Sprint 0.6B checkpoint, seed 247019, two SCM steps, embedded
guidance 4.5 and the original prompt. All 28 blocks execute; only their final FFN
projections change. Native historical samples and a repeat match exactly.
Each modified run reproduces all 56 previous projection source/grid/output
identities, per-step metrics and final latent words before any VAE work.

The final latent already includes the scheduler's output normalization. The
native pipeline then casts it to BF16, divides by VAE scale 0.41407, decodes,
applies the original resolution-binning resize/crop and image postprocessing.
The new adapter preserves that order and calls the installed native VAE decode
and image processor. Decoder-only loading assigns 196 tensors containing
159,223,171 parameters, with 318,446,342 BF16 state bytes. Encoder parameters
remain on meta. Text encoding, denoising and decoding load sequentially; only
9,568,256 GPU-allocated bytes remain after releasing denoiser state.

Decoding is untiled at the original 1024 resolution. Native raw RGB and
postprocessed pixels each contain 3,145,728 values and repeat word-for-word.
The decoder is unchanged across all controls. No image, latent or error tensor
archive is written: only identities and aggregate statistics are retained.

## Result

| Fixed projection control | Final latent relative L2 | Raw decoder relative L2 | Pixel relative L2 | Unit-range pixel PSNR |
|---|---:|---:|---:|---:|
| A8 | 4.4256% | 4.2690% | 3.0211% | 37.8928 dB |
| A9, sparse HIGH limit 4 | 2.7996% | 2.6221% | 1.8653% | 42.0813 dB |
| A9, FP32 range + valid-lane mean, sparse HIGH limit 4 | 2.4225% | 2.3381% | 1.6667% | 43.0588 dB |

Pixel RMSE is respectively 0.0127456, 0.00786932 and 0.00703166 on the [0,1]
output. Raw and pixel relative errors use different reference norms; their
percentages are not decoder amplification factors. The last row changes both
range arithmetic and the mean epilogue compared with ordinary A9. Its gain
cannot be attributed to mean correction alone. Earlier same-arithmetic mean
controls, including unfavorable cases, remain in the
[complete trajectory study](2026-12-07-sana-ragged-affine.md).

The native raw output has 9,900 components below −1 and 338 above 1. The native
postprocessed image has 27,642 zero and 1,188 unit components. Postprocessing
and BF16 rounding change the relation between raw error and final pixels; the
capsule records corresponding statistics for every variant.

## Aggregate quality does not order every error statistic

| Pixel error statistic | A8 | A9 | A9 FP32 range + valid mean |
|---|---:|---:|---:|
| Identical-value fraction | 30.8475% | 30.0785% | 31.1828% |
| 99th absolute-error percentile | 0.0351563 | 0.0195313 | 0.0234375 |
| 99.9th percentile | 0.183594 | 0.0898438 | 0.0664063 |
| Maximum absolute error | 0.675781 | 0.542969 | 0.316406 |

A8 leaves more components unchanged than A9 while having worse MSE. The combined
FP32/mean control improves MSE and the extreme tail over A9 but worsens the
99th percentile. Therefore exact-component fractions and a single percentile
cannot substitute for a declared quality criterion. These are observations on
one matched image, not a theorem about mean correction or semantic quality.

No FID, GenEval or perceptual acceptance threshold was measured. The last FFN
scope remains 16.964% of denoiser MACs and 3.2123% of the profiled cold request;
this decoder check does not enlarge the optimization's coverage. Previously
measured sparse weight/SUMW costs remain necessary, and neither pixel fidelity
nor array-vector reductions establish physical energy savings.

## Evidence and resources

The [two-payload capsule](statistics/2026-12-08-sana-decoded-quality/README.md)
contains all trajectory/call identities, raw/pixel aggregates, installed-library
and checkpoint hashes, loading state and bounded process records. Clean source
`2e55325d` executes the complete replay. Seven focused tests pass, including
native tiny-VAE decoder-only loading and cast/scale/postprocess equivalence.

All runs use 3GiB/no swap, two CPU cores, GPU allocator fraction 0.5 and a live
4GiB Windows-free-space guard. There are zero OOM events; cache-cap reclaim
does occur. Host VmHWM is 3,399,708KiB and can exceed charged cgroup pages;
it must not be described as a pressure-free or sub-3GiB process RSS result.
Peak GPU allocation across all stages is 5,329,440,768 bytes. No new model or
tensor/image copies are downloaded or persisted.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_sana_decoded_quality.py --capture results/sana-projection-capture-20261202 --dense results/sana-ragged-trajectories-20261207/report.json --sparse results/sparse-high-sana-trajectories-20261207/report.json --output results/sana-decoded-quality-replay
```

Restore the parent frozen evidence and cached pinned checkpoint first. Keep
the bounded process limits when replaying; the loader never downloads weights.
