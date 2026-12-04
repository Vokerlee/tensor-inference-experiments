# Probability mass does not determine attention-output error

One reused image supplies unchanged native DINOv3-S forwards at 256/512 px.
Four query rows per head across twelve blocks yield 72 sampled head cases per
resolution. Explicit FP32 score/softmax samples feed FP64 local product oracles;
they do not replace the model's native fused attention. No policy-modified
descriptor, recognition task or generation quality was measured.

## Controls and a counterexample

For each K group, probabilities use their current row maximum. Values use
matched per-channel INT8 scaling over that same group. Controls compare ordinary
UINT8 rounding, prefix rounding and block-scaled E4M3. Prefix rounding takes
differences of rounded cumulative probabilities and resets at group boundaries.
Half-up ties avoid an invalid 256 increment when a 255 increment follows a tie.

A centering control adds `(sum(P) - sum(decoded P)) * mean(decoded V)` to
the product. This equals applying probability errors to centered values; it
does not require another dense matrix multiplication. Its means, reductions,
scalar/vector operations, state and ports still need hardware accounting.

An exact counterexample uses `P=[255,0.49,0.49,0.02]/256`,
`V=[0,1,-1,0]`, and step 1/256. Nearest rounding loses mass 1/256 but preserves
the zero value product. Prefix rounding preserves mass exactly but produces
output −1/256. Thus a smaller mass error need not mean a smaller PV error.

For errors `e_j=P_j-decoded_P_j` and prefixes `E_j=sum(i<=j,e_i)`,
summation by parts gives
`sum(e_j V_j)=E_n V_n + sum(j<n,E_j*(V_j-V_(j+1)))`.
The variation of V and the final prefix both matter. Tests check this identity,
its norm bound, the counterexample, ties and constant-value correction.

## Sampled numerical results

The table gives summed squared product error against the **same reconstructed
INT8 V reference within each row**. Smaller is better. These sums compare
rounding choices within a resolution/group, not energy or task quality.

| Resolution / K group | Nearest UINT8 | Prefix UINT8 | E4M3 | Nearest + centering |
|---|---:|---:|---:|---:|
| 256 / 64 | 0.08116 | 0.08296 | 0.21758 | 0.05000 |
| 256 / 256 | 0.52520 | 0.26868 | 0.26389 | 0.23841 |
| 256 / 261, whole key | 0.55955 | 0.28535 | 0.27514 | 0.25134 |
| 512 / 64 | 0.11182 | 0.04109 | 0.16821 | 0.03288 |
| 512 / 256 | 0.70532 | 0.14968 | 0.19607 | 0.20535 |
| 512 / 1029, whole key | 4.85762 | 0.46269 | 0.21823 | 1.17912 |

Prefix rounding is slightly worse than nearest at 256/K64 and substantially
better at 512/K256. Centered nearest is stronger at 256/K256; whole-key E4M3 is
stronger at 512. There is no universally best policy here. INT8 V error is also
material: at 512/K256 its baseline SSE is 1.00997 against native values; adding
prefix or E4M3 P rounding gives combined SSE 1.16075 or 1.20658 respectively.

Grouping changes both P and V scales in this experiment. Distinct scale
placement and full-policy trajectories remain necessary for further comparison.

## Hardware and prior-art gate

With a K256 physical primitive, K64 scale groups cannot simply be merged into
one dot product when their scale products differ. Without an explicit alignment
or segmented path, T261 needs 5 rather than 2 K partials; T1029 needs 17 rather
than 5. Better numerical accuracy at K64 may therefore cost more issued work.

UINT8 and FP8 both occupy one byte here. Any energy advantage requires an actual
integer-versus-float implementation benefit after charging prefix/correction
logic, metadata, accumulation and operand delivery. No byte saving, speedup or
target energy result follows from this table.

[SageAttention2](https://arxiv.org/html/2411.10958v6) already combines live
quantization, smoothing and accumulation changes. The [2026 tiled-attention
disclosure](https://www.tdcommons.org/dpubs_series/10659/) explicitly describes
sigma-delta feedback; only its primary abstract was accessible. These are known
controls, not a new algorithm claim. The disclosure's tile-axis feedback and
the present within-row prefix control must not be assumed identical.

## Verification and retained evidence

All 1152 old K64 products replay exactly; an independent sequential carry agrees
on 1,114,560 prefix codes. The initial incomplete run failed on path recording;
all its 256 px arrays exactly match the corrected run. Its log is retained.
All 3456 grouping/control records and P/V/product arrays remain available in the
[verified capsule](statistics/2026-12-04-attention-mass-transfer/README.md).
