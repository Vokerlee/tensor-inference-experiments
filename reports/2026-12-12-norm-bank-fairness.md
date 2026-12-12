# Compact receiving profiles versus compact norm banks

At the same live A/S information budget, the prepared prefix profile is
tighter than the tested collapsed, full per-output and dyadically grouped
two-norm bounds throughout this fixed SANA operator data, apart from a few
equal results. Its table has more scalar fields than the compact two-norm
banks. Adding source C changes the comparison: grouped three-norm bounds
sometimes win and sometimes lose. This is a useful representation tradeoff,
not an established energy advantage or a new general scientific apparatus.

## Scope and fixed comparisons

This is complete postprocessing of the
[existing receiving-prefix pilot](2026-12-12-receiving-prefix-envelope.md).
No models, weights, new decoder inputs or receiving matrix products are
needed. The unchanged input capsule is 4,239,616 bytes, SHA256
`d9030a445c22239ae5a5a59845c455d5ef4597b129d6965bab82235fae4683d2`.

All 393,216 original cases are used: two ideal receiving contexts, INT4/8
source candidates, four inputs, all 32x32 windows, K parts 128/128/32 with
physical K128 zero padding, and eight N128 tiles. The second context includes
the repeated-centre shortcut in the ideal linear operator. Neither context
is an executed full decoder or a backend-rounding certificate.

Prepared columns contain upward FP32 norms `(d_j,m_j,q_j)` for L1, maximum
and L2 respectively. Source A/S/C are the original upward maximum, absolute
sum and square-sum/root observations. The comparisons use upward FP32
products and wordwise minima/maxima:

| Method | Prepared information | Live source information |
| --- | --- | --- |
| R2 | Global maximum d and m | A,S |
| T2 | Per-output d and m | A,S |
| G2 | Max d and m within dyadic d/m shape cells | A,S |
| T3 | Per-output d,m,q; original full baseline | A,S,C |
| G3 | Max d,m,q within dyadic (d/m,d/q) cells | A,S,C |
| Prefix | Dyadic global sorted-weight prefixes and tail slopes | A,S |

R2 is `min(UP(A*maxd),UP(S*maxm))`. T2 takes the maximum of the
per-column minima. G2 takes the maximum of the group minima. T3/G3 use
the analogous additional `UP(C*q)` term. G3 reuses the established
`norm_summary_native` grouping. Prefix is the original wordwise minimum of
its right-step and left-majorant bounds. Rounded metadata is used honestly;
exact real norms are not reconstructed from these words.

All cases satisfy `Phi_word <= T2 <= G2 <= R2` and `T3 <= G3`.
All grouped bounds also stayed below the upward doubled full bounds in this
data, with finite doubling headroom throughout. This check is not a blanket
native factor claim for arbitrary arithmetic or overflowing intermediates.
The unit controls retain those exceptional cases explicitly.

## Results at the same A/S source budget

Each group below contains 32,768 original cases. A ratio above one means
that the grouped two-norm bound is larger than the prefix bound.

| Ideal context | Bits | K part | Median G2/prefix | Maximum G2/prefix | G2 below/equal prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conv | 4 | 0 | 1.2918 | 2.1803 | 0 / 0 |
| Conv | 4 | 1 | 1.2870 | 2.3660 | 0 / 0 |
| Conv | 4 | 2 | 1.2063 | 2.0234 | 0 / 1 |
| Conv | 8 | 0 | 1.2269 | 2.2078 | 0 / 0 |
| Conv | 8 | 1 | 1.2251 | 2.3543 | 0 / 0 |
| Conv | 8 | 2 | 1.2017 | 1.9979 | 0 / 3 |
| Conv + repeat | 4 | 0 | 1.2304 | 2.1803 | 0 / 0 |
| Conv + repeat | 4 | 1 | 1.2605 | 2.3660 | 0 / 0 |
| Conv + repeat | 4 | 2 | 1.2063 | 2.0234 | 0 / 1 |
| Conv + repeat | 8 | 0 | 1.2175 | 2.2078 | 0 / 0 |
| Conv + repeat | 8 | 1 | 1.2185 | 2.3543 | 0 / 0 |
| Conv + repeat | 8 | 2 | 1.2017 | 1.9979 | 0 / 3 |

The full per-column T2 reference also never beats prefix in these data.
That matters: the difference is not explained only by a poor grouping of
two-norm columns. It reflects the richer receiving-weight shape represented
by the prefix profile. R2/G2 equality is common here, despite their different
table sizes. This observation is restricted to the archived operator and
candidate residuals; it is not a theorem that prefix dominates T2 universally.

## What the smaller tables actually contain

The old full T3 bank has 384 scalar fields per N128 receiving tile. The
tested compact banks have much smaller payloads:

| Method | Observed scalar fields per profile | FP32 scalar payload |
| --- | ---: | ---: |
| R2 | 2 | 8 B |
| G2 | 2–10 | 8–40 B |
| G3 | 3–21 | 12–84 B |
| Prefix | 15 | 60 B |

These are field payloads, excluding headers, indices, scales, alignment,
preparation and table service. G2/G3 query all their prepared groups;
the prefix query selects neighbouring ranks and performs its scalar bound
operations. Field count alone does not determine service latency or energy.

G3/prefix group medians range from about 0.9221 to 1.0618. Both win and lose
within groups. G3 requires C, and hence per-entry source squares, a reduction
and a root in the declared reference. Prefix uses A/S only. The comparison
does not price those operations or establish a universally best observer.
The original sharp-envelope/actual-error gap remains; changing a table
representation has not established final neural-network quality.

## Reproducibility and preservation

[Hosted run 49013371981](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49013371981)
used source `7348f2e9c61439b11ade1d92f4b11db719bde3b5`, immutable tag
`research/norm-bank-fairness-source-20261212`. Ten dedicated tests passed.
An independent integer-significand oracle regenerated all 1,572,864 derived
bound words and all 393,216 archived T3 words. It verified all 48 banks,
96 chunks, whole-array hashes and all 12 groups' descriptive statistics.
It imports no producer grouping or bound implementation.

[The evidence manifest](statistics/2026-12-12-norm-bank-fairness/manifest.json)
identifies the unchanged input and all source/log hashes.
[The two-member capsule](statistics/2026-12-12-norm-bank-fairness/evidence.zip)
stores complete membership/maxima/field metadata, every group comparison,
zero/infinite/headroom counts, and per-chunk and whole-array value hashes.
The derived arrays are regenerated exactly from the retained old capsule
and frozen source; a duplicate NPZ is not archived. The full compressed job
log is retained. The capsule is 46,368 bytes.

Producer: 2.49 s CPU, 3.07 s wall, 76,040 KiB peak RSS. Independent audit:
4.37 s CPU, 7.24 s wall, 106,584 KiB peak RSS. These are bounded hosted
verification costs, not accelerator timing. No local numerical execution,
models/weights, new receiving products, Torch/diffusers installation, paid
runners, caches or artifacts were used. The existing 512 MiB, 180 s CPU,
200 s stage wall, eight-minute job and 8 MiB capsule caps were unchanged.
