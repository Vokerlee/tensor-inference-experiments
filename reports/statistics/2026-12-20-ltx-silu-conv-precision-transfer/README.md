# Fixed LTX retention through SiLU and the following convolution

The [native LTX SiLU holdout](../2026-12-20-ltx-native-silu-order/README.md)
found one fixed E4M3 mask that preserves its local contract at two
resolutions. This check carries the same stored representations through
the following native convolution. It asks whether choosing a format at
the SiLU boundary alone gives the same answer when a real matrix
receiver is included.

## Reconstruct the connected cut

Use both original cuts of the first decoder mid-block pair. One takes
the input convolution output, while the other takes the BF16 residual
sum with the preceding block's second convolution. Reuse the original
inverse RMS statistic, the exact versioned affine modulation from the
pinned checkpoint, and the same finite BF16 RMS/affine/SiLU operations
as the original holdout. Check the modulation range identities before
reading any new weights.

Assemble the entire captured field from the nonoverlapping positions at
128 and 256. Require all output sites to be covered. Reconstruct the
following convolution's 3D windows with repeated temporal edges and
zero spatial padding. Check every patch against the archive. The wide
BF16 receiver must match the captured convolution input bit for bit.
This allows all sites to be perturbed together under each fixed mask
and preserves the real spatial and temporal overlap. A row is not
evaluated in isolation from the other modified source rows.

Read only two N128 weight panels from the pinned BF16 tensors.
Use output indices 0–127 on the first cut and 896–1023 on the second.
The model is never instantiated. The retained LFS identity and bounded
range hashes record the source and the captured bias must match the
requested range. Evaluate the archive's convolution consistency bound
against the native output for those channels. Compare narrowing to the
same FP64-reduced, BF16-rounded reference for each receiver. The
capture supplies an independent native comparison and uses its
original GPU arithmetic.

## Freeze the precision choices

Keep the previous mask with first and last N128 activation panels raw
and six middle panels E4M3. Also use raw BF16, E4M3 or INT4 on all
seven eligible panels, and each substitution of one previously E4M3
panel with INT4. Every candidate keeps the final exact panel and
the receiver's original inverse RMS. Use the existing 1,536 B
arena, 32 B alignment, 32-tick arrival gap and fixed policy costs
at the SiLU boundary.

Apply the prior absolute RMS budget of 1/32 at SiLU. At the
convolution, check that same numerical threshold and, separately,
a relative row-RMS limit of 1/256. The relative comparison was
added after the absolute control revealed different output scales.
It divides the RMS perturbation in each N128 result by the RMS
of the matched wide result. These are local experimental contracts.

Enumerate all 16,384 fixed masks on the seven eligible panels using
the same static lifetime accounting, including exact exponent
storage. The finite SiLU uses the original inverse statistic, so
the input differences from separate channel panels are independent.
Reuse their summed squared errors at SiLU and their linear
convolution contributions before the common BF16 rounding.
Bound sensitivity to FP64 evaluation order before the cast. Use a
direct convolution for masks with ambiguous classification and
independently re-execute each selected mask. Pick by maximum row
ticks, then peak bytes, under the declared capacity. Also find
the smallest peak allowed by the same numeric constraints.
Freeze the policies at 128 before replaying them at 256. Exhaustive
selection on the 256 capture is a separate retrospective control.
The 256 capture shares media and timestep with calibration.

## Results

The original mask passes SiLU at all 320 positions. Extending the
same absolute number to the convolution fails on 259 positions.
This includes 29 and 21 out of 32 on the two calibration cuts,
and 100 and 109 out of 128 at the larger resolution.

At 128, SiLU alone admits 46 and 26 masks at 1,536 B. Checking
the convolution at the same absolute threshold admits zero.
The smallest checked peaks that satisfy both are 1,888 B and
1,920 B on the respective cuts, using exact storage. Those two
masks transfer numerically. They peak at 1,888 B and 1,952 B
at 256, so the second needs more space than predicted from
the smaller capture.

The absolute comparison applies equal numerical thresholds to
outputs with substantially different scales. The FP64-reduced
wide reference itself differs from the native convolution by
up to 0.6124 absolute RMS, or 0.435% relative RMS across all
sites, despite exact input bytes and a passing native consistency
envelope. Even the wide reference exceeds 1/32 absolute RMS
from native on 207 positions. The large absolute treatment
effect is reported relative to the matched wide calculation.
It does not establish a native error allowance of that size.

Under the relative convolution limit of 1/256, the original
mask fails on 3 and 1 calibration rows and 6 and 5 held rows.
Selecting with convolution at 128 changes which panel stays
wide on both cuts and passes all calibration rows at the same
1,472 B peak and 390 model ticks. On the 256 capture, the
frozen new masks still fail on 5 and 4 rows, respectively.
The downstream check matters even after normalizing for the
output scale. Passing the smaller capture does not guarantee
portability of the resulting mask.

| Cut | Resolution | Masks passing SiLU at 1,536 B | Also pass convolution, absolute | Also pass convolution, relative | Minimum peak, relative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Convolution → SiLU | 128 | 46 | 0 | 22 | 1,440 B |
| Convolution → SiLU | 256 | 31 | 0 | 0 | 1,600 B |
| Residual → SiLU | 128 | 26 | 0 | 14 | 1,472 B |
| Residual → SiLU | 256 | 21 | 0 | 0 | 1,632 B |

The retrospective 256 search finds zero fixed masks at 1,536 B on
either cut under the relative allowance. Within this menu, it
recovers a fixed solution by increasing peak space by 64 B or 96 B.
Both minimum-capacity masks then take 397 model ticks at the SiLU
service boundary. This isolates an accuracy-caused capacity gap
against the strongest searched static masks. It does not show
that a dynamic policy can close the gap at the smaller capacity.
The audit required no direct repair of ambiguous mask classifications.
The archived mask and the selected candidates were re-executed
with a direct convolution.

The measured cuts cover one N128 output panel on each convolution.
All spatial sites within the two sampled fields are included.
The two resolutions share the original media and decoder time.
Conv3D runtime, a full train or inference pass, and device energy
are outside this experiment. The footprint and timing refer to
the inherited vector-side storage schedule only.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/ltx_silu_conv_precision_transfer.py --output result.json
```

[Results](result.json) preserve the mask inventories, reference
discrepancies and 33,051,136 B of authenticated checkpoint range
descriptors. No checkpoint weights are retained in the artifact.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50617979484)
used source snapshot `snapshot/ltx-silu-conv-precision-transfer-20261220`.
