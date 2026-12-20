# A dynamic attention center as output projection bias

[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens/blob/a634e5757cd2ae43add9beb492be7a2dfb443a30/transformer_lens/HookedTransformer.py#L1864)
folds a fixed value bias under unit row mass at checkpoint load. The
[centered-score replay](../2026-12-20-sana-centered-score/README.md)
instead supplies a center from the current input. This comparison tests
whether its projection can be computed without another backing read
of the next matrix's weights. The
[versioned SANA geometry](../../../models/sana-sprint-06b/geometry-2026-11-23.json)
gives M1024, K1152 and N1152 for the output projection. That record
preserves the operation geometry. It supplies neither native weights
for this cut nor matched native attention rows.

## What moves across the projection

Write the centered quotient for head (h) as
(z_h=qR_h/(m_h+epsilon)). Its reconstructed output is

[
z_h + c_h - c_h rac{epsilon}{m_h+epsilon}.
]

The fold moves the common (cW) into the projection bias. The
query-dependent remainder stays with the query. If the full normalized
mass is known to equal one with epsilon absent, this remainder vanishes.
In the linear case a two-head scalar witness has projected center zero
and an omitted correction of magnitude 0.6. A zero sum of the head
centers at the output is insufficient for omitting the distinct
mass corrections.

The mixed-format control picks a common BF16-representable center
before choosing FP8 or the wide score route. The wide fallback
returns a centered value with the same correction rule. It cannot
return an already restored row and pay the common projected center
again. The intentionally inconsistent fallback fails all 288
controlled rows at the declared residual-output tolerance.

Both sides of the comparison use the same staged FP32 contraction
and BF16 cast. In the explicit route the center is added before
that cast. In the folded route the epsilon-adjusted residual is
cast and the projected center is added after the following GEMM.
The two finite operation orders give different outputs even though
the real expression with the full mass correction agrees. The
replay checks both orders with deterministic signed projection
weights and a rounded gate and residual join patterned on the
SANA block. Those projection weights and skips are controlled
fixtures.

| Family | Explicit and folded each pass against the wide receiver | Folded versus explicit within tolerance |
| --- | ---: | ---: |
| Smooth | 72 / 72 | 72 / 72 |
| Balanced signs | 72 / 72 | 72 / 72 |
| Outlier | 58 / 72 | 72 / 72 |
| Small denominator | 36 / 72 | 72 / 72 |

Tolerance is the maximum absolute residual-output difference against
the stated reference, with a threshold equal to its maximum magnitude
divided by 128. On 48 archived post-softmax P/V rows with a separate
controlled projection, exact unit-mass folding still changes all 48
finite outputs. All 48 remain within the declared folded-versus-explicit
tolerance. No native network-output guarantee follows from these checks.

## Same weight inventory

The projection calendar uses weight groups sized to fit the 2 MiB
argument store, one 128-row matrix context, and two output buffers.
It charges the shared backing, array programming, result and vector
services and compares row tiles of 64, 96, 120 and 128. It tries three
placements of the extra center row:

- Put it in the first cohort. With a full 128-row context, this shortens
  the first data cohort to 127 rows and can require one more cohort.
- Return and reload its FP32 partial through the result port. The
  128 data rows keep their original context.
- Compute it in a prepass over the resident RHS group. This reprograms
  the blocks for the data cohort and leaves the backing traffic unchanged.

Each adds 81 center issues. They still load only 2,654,208 weight bytes
from backing. The prepass adds a full 2,654,208 bytes of array
programming at the winning narrow-port configuration. The spill
version instead adds 36,864 B of FP32 spill writes and the same
amount of reads. Each retained output-center vector has 4,608 B.
The timed cut ends at output projection delivery. The residual
join above extends the numerical test only.

| Backing/result/RHS B per tick | BF16 projection | Best projection with bias folding | Best placement |
| --- | ---: | ---: | --- |
| 32 / 128 / 256 | 431,488 | 431,560 | Resident prepass |
| 256 / 256 / 256 | 211,328 | 212,607 | Partial spill |
| 256 / 1024 / 1024 | 136,736 | 136,975 | Partial spill |

The narrow-port prepass adds 72 ticks in this schedule. Its extra
RHS programming is largely hidden by existing work. This is a
realized model schedule, conditional on the resident weight buffer
and ports, with no second backing load.

## Matched preceding stage

Append the tested projection to the
[centered-attention cut](../2026-12-20-sana-centered-score/README.md)
without assuming overlap between cuts. The preapproved folded
control grants preformatted FP8 and the previous ideal fused
source timing. The guarded case grants the previously priced
six-byte forwarded decision and the same favorable source-side
restoration. It has no fallback cost. The folded controls need
either the epsilon remainder to be handled in that source cost
or an independently verified omission budget. They do not prove
that a native input supplies either condition.

| Backing/result/RHS B per tick | BF16 total | Explicit FP8 total | Preapproved folded FP8 | Guarded folded FP8 |
| --- | ---: | ---: | ---: | ---: |
| 32 / 128 / 256 | 541,328 | 546,059 | 531,579 | 547,974 |
| 256 / 256 / 256 | 279,336 | 311,095 | 291,894 | 301,398 |
| 256 / 1024 / 1024 | 196,209 | 228,384 | 208,143 | 223,257 |

Only the preapproved narrow case improves on BF16, by 9,749 ticks
for both modeled cuts combined. The guarded narrow case still
loses by 6,646 ticks before paying for any rejected row. Moving
the correction and reusing W do not pay for that guard under the
tested source and resource schedule.

## Reproduction

```sh
python3 scripts/sana_projection_bias_calendar.py --output /tmp/sana-projection-bias.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50557323566)
and [complete calibration and schedules](result.json). The first hosted
attempt stopped when sparse checkout omitted the existing shared
quotient coding helper. The final workflow includes it.
