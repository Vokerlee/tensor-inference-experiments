# Cheap source observations and prepared receiving profiles

The fixed pilot separates two different losses: approximating a receiving
envelope with a small weight summary, and bounding an actual signed residual
using only its maximum and absolute sum. The compact profile closely matches
the sharp **real capped-L1 uncertainty-set envelope** on these inputs. That
envelope remains substantially above the sampled actual receiving errors.
Improving its representation alone cannot remove that remaining gap.

This is one operator-level experiment, not a neural-quality, energy or
novelty result. The sharp envelope is a classical rearrangement/LP bound.
It is not proved minimax-sharp for the finite BF16/POT quantizer domain.

## Fixed inputs, receiving contexts and arithmetic

All four previously captured SANA Sprint 0.6B decoder arguments are used,
without generating images or running a model. These are already-scaled
BF16 decode arguments stored as FP32 `[4,32,32,32]`. The old archive's raw
and image outputs are not loaded. The archive and pinned weight provenance
are recorded in [the evidence manifest](statistics/2026-12-12-receiving-prefix-envelope/manifest.json).

Only `decoder.conv_in.weight`, FP32 `[1024,32,3,3]`, is range-fetched from
revision `aa76e7f4f4928f378716b6716a2130fba3caf5b1` and rounded to BF16
nearest-even. The selected slice is 1,179,648 bytes. The entire 1.249 GB
checkpoint is never fetched. Full-file identity is checked against pinned
LFS metadata; a partial fetch cannot verify the full-file byte hash. The
actual slice hash is retained, and tensor values remain temporary on the
hosted runner.

The two declared ideal linear receiving contexts are the convolution alone
and convolution plus a repeated centre-pixel shortcut. In the latter,
`W_eff[9*floor(j/32)+4,j] = W[9*floor(j/32)+4,j] + 1` exactly.
This does not rewrite an executed kernel or establish historical package
identity. Bias cancels in the ideal input-error difference. Convolution
rounding and the separate shortcut addition require their own error terms.

Candidates are symmetric POT INT4 and INT8, with limits 7 and 127 and one
current-input scale per spatial pixel's 32 channels. Integer coding is
nearest-even; reconstructions must be finite BF16. These are proposed
candidate encodings, not existing FP8 modes or measured INT throughput.
The same encoded source is shared across both contexts and every N tile.

The convolution is flattened in `[channel,ky,kx]` order. Physical K128/N128
blocks give real K parts 128,128,32, with 96 known zeros in the last part,
and eight N tiles. No M128 constraint or INT8-to-FP8 geometry equivalence is
introduced. Every one of the four inputs' 32x32 padded windows is retained.

## Observations and compared decoders

For source residual `e=x-q`, live upper observations are `A >= max(abs(e))`
and `S >= sum(abs(e))`. The software source reference rounds absolute values
upward to FP32 and uses an upward binary reduction tree. The stronger
three-norm baseline additionally obtains an upward squared-sum/tree/root
bound C on `norm2(e)`. All these operations have a cost; none is declared
free hardware.

The sharp real reference is
`Phi = max_j [A*P_j(floor(t)) + (Sbar-floor(t)*A)*v_j,next]`, where
`A=min(A,S)`, `Sbar=min(S,K*A)`, `t=Sbar/A`, and P contains sorted
absolute-weight prefixes. Zero-source shortcuts precede metadata evaluation.

The compact prepared profile retains dyadic-rank global prefix maxima F and
next-weight maxima V. With neighbouring ranks `L<=t<=R`, its two bounds are
`A*F(R)` and `A*F(L)+(Sbar-L*A)*V(L)`. Their minimum is between Phi and
`sqrt(2)*Phi` in real arithmetic. The maximum over prefix curves need not
be concave, so chord interpolation would be unsafe. Native queries use
upward metadata, nonnegative remainder, products and addition. A universal
native `sqrt(2)` factor is not asserted.

The full per-output three-norm comparison is
`T3=max_j min(A*norm1(w_j), S*max(abs(w_j)), C*norm2(w_j))`, with upward
prepared norms and upward FP32 products. It has additional source information
and can therefore lie below Phi without a soundness violation.

## Complete numerical results

The successful run preserved and independently replayed all **393,216**
`context x encoding x input x y x x x Kpart x Ntile` cases, all 24,576
source-statistic rows and all 48 prepared profiles. The real approximation
inequalities and native soundness checks passed in every case. No sharp
bound, sampled actual error or prefix bound was zero or infinite here.

The following are descriptive per-group quantiles; groups each contain
32,768 bound cases. Exact full statistics remain in `summary.json` and all
per-case words remain in `arrays.npz` inside
[the complete capsule](statistics/2026-12-12-receiving-prefix-envelope/evidence.zip).

| Ideal context | Bits | K part | Median compact/ideal-sharp | Median compact/T3 | Compact below T3 / cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conv | 4 | 0 | 1.0223 | 0.9860 | 16,477 / 32,768 |
| Conv | 4 | 1 | 1.0203 | 1.0617 | 12,788 / 32,768 |
| Conv | 4 | 2 | 1.0314 | 1.0845 | 9,853 / 32,768 |
| Conv | 8 | 0 | 1.0166 | 0.9661 | 18,741 / 32,768 |
| Conv | 8 | 1 | 1.0152 | 1.0158 | 14,816 / 32,768 |
| Conv | 8 | 2 | 1.0250 | 1.0434 | 12,576 / 32,768 |
| Conv + repeat | 4 | 0 | 1.0162 | 0.9544 | 16,483 / 32,768 |
| Conv + repeat | 4 | 1 | 1.0150 | 0.9569 | 16,403 / 32,768 |
| Conv + repeat | 4 | 2 | 1.0265 | 1.0845 | 9,853 / 32,768 |
| Conv + repeat | 8 | 0 | 1.0125 | 0.9468 | 18,743 / 32,768 |
| Conv + repeat | 8 | 1 | 1.0112 | 0.9418 | 17,884 / 32,768 |
| Conv + repeat | 8 | 2 | 1.0215 | 1.0434 | 12,576 / 32,768 |

Across these groups, ideal compression adds about 1.1–3.2% at the median;
the largest observed ideal ratio is 1.11172. Additional native inflation
above that ideal compact bound is at most 1.000000118 here. The real
`sqrt(2)` bound was checked exactly with integers, rather than inferred from
these decimal quantiles.

At fixed positions `(0,0),(0,31),(15,15),(31,31)` in every input/encoding/
context, all 128 signed outputs per tile were recomputed exactly. The 1,536
partial dot vectors and 512 full-K sum vectors retain canonical hashes,
maxima and witness outputs. The independent audit reconstructs every vector.
The sharp-upper-word/actual-error group medians are **3.10–4.79**, with
observed sample ratios 1.185–11.282. This sample is fixed, not a complete
actual-error evaluation of all windows. The remaining gap includes the
chosen real uncertainty relaxation, possible quantizer constraints and
signed cancellation; it is not a finite-domain impossibility theorem.

The observed S/A medians are about 47–55 for the full K parts and 13–14
for the final part. Treating every part as a dense physical K128 population
would therefore obscure both the real 32-entry tail and residual structure.

## What is and is not gained

A K128/N128 profile has 15 FP32 fields, 60 scalar payload bytes, compared
with 1,536 bytes for the particular uncompressed full three-norm bank.
It also removes per-entry squares and the source square root. This is an
interface-level resource comparison, not a total cost or energy saving.
Existing compressed norm banks can be much smaller than the full baseline;
the table does not establish optimality against them. Even the simpler
same-source collapsed two-norm bound needs only two prepared scalars.

Sorting/preparation, headers/shared scales/alignment, metadata fetching,
service latency, candidate generation, retention/re-reading and fallback
must be paid. Multiple output tiles and causal readers cannot be treated
as free independent copies of the source. Prepared sums may overflow before
the final source-scaled product; the explicit unit control retains this
negative case. Normalization or wider preparation is not supplied silently.

The compact bound sometimes beats T3 and sometimes loses. Its small
representation gap is encouraging for this representation, but the much
larger sharp-envelope/actual gap argues against another metadata-only
refinement as the next scientific step. A useful next test must distinguish
the value of extra source information or a changed semantic claim from a
better decoder of the same observations. It must price source availability
and compare with already compressed baselines. This operator pilot alone
does not establish the desired general scientific apparatus.

## Reproducibility and failed attempt

[Successful hosted run 49011381640](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49011381640)
used source `10d9a141c845139a1789d4f191c919b8013e3d32`, immutable tag
`research/receiving-prefix-source-v2-20261212`. Sixteen analytical/codec/
range tests passed before acquisition. The independent oracle imports no
producer algorithms and uses separate exact-integer and uint64 rounding
implementations. Exact receiving products are offline verification only.

[Attempt 49011201066](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49011201066)
stopped at the last K part because NumPy padding introduced scalar types
rejected by the exact-integer interface. Its full log, capsule and immutable
source are preserved. It stopped before the first context checkpoint, so
its partial arrays are unavailable and no successful numerical result is
claimed for that attempt. The correction creates explicit Python-integer
zero lanes and adds a dedicated control. Later runs retain complete-part
checkpoints if a subsequent stage fails.

Both numerical stages stayed below the unchanged hosted CPU/wall/memory
limits: producer 22.82 s CPU, 25.14 s wall, 145,080 KiB peak RSS; audit
29.48 s CPU, 31.03 s wall, 189,252 KiB peak RSS. These are hosted verification
costs, not accelerator timing. No local numerical code, model downloads,
Torch/diffusers installation, paid runners, caches or artifacts were used.
The successful four-member capsule is 4,239,616 bytes, within the existing
8 MiB guard. Hashes and full compressed logs are retained with the manifest.
