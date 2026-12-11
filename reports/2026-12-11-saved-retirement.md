# Oracle admissions are not the same as an affordable runtime gate

Removing the true-output norm does not preserve the earlier apparent payback.
For the primary LTX A8/Gershgorin/bias-cap comparison at a 2% budget and risk
0.001, the full-cheap-then-full-reference route costs at least 1.0994 times
the fixed-high service baseline, even before observer overhead. At 5%, about
10% remains in the most favorable reference-price scenario, but the old
Cantelli control already provides that opportunity. These are selected-panel
service-demand projections, not measured device speed or energy.

## Executed evidence and scope

[Run 48788359550](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48788359550)
passed 11 analytical tests, the complete producer and an independent scalar/
count audit of 1,631,232 row-region decisions, 17,280 cohort-region decisions
and weighted cost aggregates. Immutable numerical source:
`40c03bcac91cf7f3b719baa5e32abdbe4b340a26`, tag
`snapshot/saved-retirement-2026-12-11`.

All 20 original cases and 1,888 rows remain: A4/A6/A8, four relative budgets,
three risks, both receiver coefficients and all three bias variants. The
methods are old Cantelli, range-Hoeffding, the source-law hull and their
deterministic pre-coin minimum. Row and whole-cohort contracts are separate.
Original oracle-admission counts match the earlier reports exactly.

The [complete evidence](statistics/2026-12-11-saved-retirement/README.md)
retains all squared radii, categorical regions and weighted cost bounds.
Previously audited [MGF profiles](2026-12-11-saved-mgf.md) are hash-bound inputs;
the new auditor replays the transformation and costs rather than recomputing
those profiles or raw neural products. No candidate draws or live gate ran.

## A candidate-only gate has an offline acceptance bracket

Suppose a radius r, fixed before the candidate's coins, bounds disagreement
between cheap output z and reference y with probability at least 1−alpha.
A classical sufficient relative-error test uses only z at retirement:

`(1 + epsilon) * r <= epsilon * ||z||`.

On rejection, the same-input high reference is computed and emitted before
dependent work commits. The served-result failure mass is bounded by alpha
under the radius contract. Failure conditional on acceptance need not be
bounded by alpha. The tests include an exact example where these differ.

The saved true norm is used only to prescreen this possible algorithm:

| Radius condition | Consequence under the radius contract |
| --- | --- |
| r <= epsilon/(1+2*epsilon) times ||y|| | Acceptance throughout the radius event; probability at least 1−alpha |
| Between that threshold and epsilon times ||y|| | Acceptance probability unresolved by these norms |
| r > epsilon times ||y|| | No acceptance on the radius event; probability at most alpha |

Zero reference norms are retained. The source-only FP64 radii do not enclose
both real finite kernels automatically: the additional kernel-error allowance
is zero in this explicitly optimistic prescreen. It is not a native certificate.

## Weighting the actual work changes the conclusion

For LTX A8 at risk 0.001 with Gershgorin metadata and the source-bias cap:

| Budget | Method | No good-event acceptance | Unresolved | Radius-event acceptance |
| --- | --- | ---: | ---: | ---: |
| 2% | Old Cantelli | 11 | 0 | 1 |
| 2% | Source-law hull | 6 | 2 | 4 |
| 2% | Pre-coin portfolio | 6 | 2 | 4 |
| 5% | Old Cantelli | 3 | 0 | 9 |
| 5% | Source-law hull | 3 | 0 | 9 |
| 5% | Pre-coin portfolio | 3 | 0 | 9 |

The earlier six oracle admissions at 2% become four radius-event passes plus
two unresolved cases. More importantly, the twelve cases have different K
and therefore different work. Counting accepted cases equally overstates
payback when rejected cases are expensive.

Let CL be the complete cheap cost, CO observer/retention/control cost, CR the
additional reference-after-cheap price, CH the fixed-high cost and a the
acceptance probability. In one declared unit the route costs
`CL + CO + (1-a)*CR`. CR is not assumed to be the standalone high price.

With zero CO, native high/cheap issue counts and the stated price scenarios,
the portfolio's LTX cohort cost relative to fixed high is:

| Additional reference price CR/CH | 2% budget: lower–upper | 5% budget: lower–upper |
| --- | ---: | ---: |
| 1.00 | 1.0994–1.2669 | 0.8996–0.9006 |
| 1.25 | 1.24925–1.458625 | 0.9995–1.00075 |
| 1.50 | 1.3991–1.65035 | 1.0994–1.1009 |

One minus these costs gives remaining normalized observer headroom; negative
values are retained. The 5% window almost disappears with a 25% premium on
the paired reference. A separate per-row gate does not rescue the primary
5% case: even its optimistic lower cost is 1.03488125 at price 1.00.
ConvNeXt V2 and SANA have no primary whole-cohort opportunity in the displayed
2%/5%, risk 0.01/0.001 settings. Every other grid cell remains in the capsule.

## Native service and retention obligations

The service scenario streams M rows into N128 primitives, with BF16 K128 and
a **proposed** integer K256 carrier. This does not equate integer A8 to an
existing FP8 implementation. A4/A6 use that same carrier and receive no extra
assumed width speedup. High/cheap issues per row are ceil(K/128) and ceil(K/256).
SANA K=2880 therefore needs 23 versus 12 issues, rather than a factor two.
Each evaluated receiver contains only 128 selected output coordinates.
Neither the metric nor the fallback cost of a complete logical GEMM spanning
many N panels was evaluated by silently extrapolating these cases.

Source/result/weight bytes and scalar norm work are recorded per case. The
largest selected source requires 4 MiB of BF16 data; its N128 result needs
64 KiB in FP32. That storage must remain available until acceptance or replay.
Coefficient preparation, weight residency, ingress/egress, random generation,
table ports, setup, stalls and actual vector-unit rates are not measured.
Larger paired-reference prices model extra cost in baseline-equivalent units;
they are not measured issue counts or physical energy coefficients.

## Decision

Do not implement this complete-cheap/full-reference route for the primary
strict 2% scenario on the strength of the previous six-of-twelve count. Its
optimistic cost bracket already fails before paying observations. The wider
5% window remains a comparison control, not a new improvement over old Cantelli
or evidence of superiority to a quality-acceptable fixed-low baseline.

This finding excludes neither direct before-product absolute-budget selection
nor another information-acquisition or partial-work strategy. Such a strategy
needs its own matched error contract and paid dataflow; the previously slow
reference-prefix implementation is not revived. The next mechanism must change
the information/work tradeoff rather than repeat the same threshold grid.

All probabilities require the declared joint error law. Matrix-local fidelity
is distinct from final-task quality, and selected-panel weighting is not a
network frequency model. Host test/producer/auditor times were 0.39/1.13/2.06
seconds with peak RSS 55,064/59,504/66,500 KiB. They describe validation only.
