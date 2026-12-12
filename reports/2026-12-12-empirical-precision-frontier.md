# Receiver weighting changes ordering, but does not generally improve the frontier

The earlier ConvNeXt result of 17 versus 25 A8 selections at a 2% local error
budget did **not** establish better attainable decisions from receiver-diagonal
weighting. Exhausting both threshold families gives **26 A8 selections for
each score**, without observed violations. The extra metadata cannot be
justified there by the earlier comparison of fitted working points.

One of the sixteen operator/budget combinations does show a small advantage
at zero observed violations: SANA operator 1 at 1% admits 21 A8 rows with
receiver weighting versus 19 with the source-only score. Other risk allowances
give crossing frontiers; neither score uniformly dominates. These are
label-using discovery-corpus opportunities, not calibrated deployment results.

## Question and immutable observations

The [preceding experiment](2026-12-12-empirical-precision-transfer.md) retained
source-only and receiver-diagonal scores, numerical squared relative output
errors and all 64 held-out policy decisions. This readout uses only that
capsule: 352 rows, four complete receiving weight operators and candidate
activation widths 4, 6 and 8 bits, with the original BF16 source as fallback.
The same fixed W8 reference applies throughout. No weights, captures,
quantizer passes, random draws or receiving matrix products are added.

For a row and candidate mode, let its nonnegative score be `s`. A threshold
admits that mode when `s <= threshold`; the lowest-cost admitted mode is used.
All equal-score events enter together. A common positive calibration factor
`a` in `a*s <= epsilon^2` merely changes the threshold to `epsilon^2/a`.
It therefore preserves the full attainable action family, including when
candidate scores or actual errors are nonmonotone in bit width. This is
elementary threshold algebra, not a new calibration theorem.

For each operator and score, enumerate all distinct candidate scores and add
a separate pure-BF16 control. Retain every raw state, chosen mode for every
row, action counts, logical source payload and unsafe counts at all four
parent budgets. An unsafe row has stored squared relative error strictly
greater than `epsilon^2`. BF16 fallback has zero error relative to that same
reference. Never stop at the first unsafe state: a cheaper candidate may be
more accurate than an intermediate candidate.

The saved floating values are treated as exact rationals for ordering and
decisions. This does not turn the underlying empirical output errors into
certified numerical bounds. Labels annotate and choose oracle thresholds;
there is no claim of held-out threshold calibration in this readout.

## Complete zero-violation comparisons

Each entry is the minimum logical source payload among the corresponding
threshold states with **zero observed unsafe rows**, in bits. Thresholds may
differ across columns, operators and budgets. The final column allows a
label-aware independent choice per row and is a stronger offline control.

| Operator | Relative budget | Source score | Receiver-diagonal score | Per-row oracle |
|---|---:|---:|---:|---:|
| ConvNeXt, 256 rows | 0.5% | 3,145,728 | 3,145,728 | 3,145,728 |
| ConvNeXt, 256 rows | 1% | 3,145,728 | 3,145,728 | 3,145,728 |
| ConvNeXt, 256 rows | 2% | 2,985,984 | 2,985,984 | 2,543,616 |
| ConvNeXt, 256 rows | 5% | 1,585,152 | 1,585,152 | 1,575,936 |
| SANA operator 1, 32 rows | 0.5% | 1,474,560 | 1,474,560 | 1,474,560 |
| SANA operator 1, 32 rows | 1% | 1,036,800 | 990,720 | 898,560 |
| SANA operator 1, 32 rows | 2% | 806,400 | 806,400 | 806,400 |
| SANA operator 1, 32 rows | 5% | 576,000 | 576,000 | 576,000 |
| SANA operator 2, 32 rows | 0.5% | 1,474,560 | 1,474,560 | 1,474,560 |
| SANA operator 2, 32 rows | 1% | 1,474,560 | 1,474,560 | 1,474,560 |
| SANA operator 2, 32 rows | 2% | 1,428,480 | 1,428,480 | 1,405,440 |
| SANA operator 2, 32 rows | 5% | 737,280 | 737,280 | 737,280 |
| SANA operator 3, 32 rows | 0.5% | 1,474,560 | 1,474,560 | 1,474,560 |
| SANA operator 3, 32 rows | 1% | 1,474,560 | 1,474,560 | 1,474,560 |
| SANA operator 3, 32 rows | 2% | 1,428,480 | 1,428,480 | 1,198,080 |
| SANA operator 3, 32 rows | 5% | 737,280 | 737,280 | 737,280 |

At 2% the two ConvNeXt optima differ on four input rows but select the same
26 A8 rows in total; both have 230 BF16 fallbacks. At 1% the SANA operator-1
difference is two additional A8 rows, saving 46,080 logical bits versus the
source-score optimum before all added costs. This narrow advantage is not
evidence of a general or practical improvement from weighting.

At 5%, both SANA operator-1 threshold families reach 28 A6 and four A8 rows,
matching the per-row oracle. Uniform A8 there costs 737,280 bits; uniform A6
has four unsafe rows. The preceding transferred calibration selected no A6
rows. Thus useful information in a score family can be lost by its calibration;
this does not establish a transferable way to recover it.

For every budget, the capsule also retains both complete matched comparisons:
minimum payload at each allowed unsafe-row count and minimum unsafe count at
each attainable payload allowance. For ConvNeXt at 2%, diagonal weighting is
strictly cheaper at 108 risk allowances and source-only at 71; at 5% these
counts are two and seven. Allowances share the same rows and are correlated
descriptions of a frontier, not independent samples or statistical wins.
Do not pool them into an accuracy or energy result.

## Execution and independent replay

[Run 48932057612](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48932057612),
job 150496464331, succeeded on its first attempt at source
`8d754a2e9145018f26e89a92c51e5a2947d4943a`.

- Six tests cover unsafe intermediate precision followed by recovery, atomic
  safe/unsafe ties, zero scores, exact rational boundaries, positive scaling,
  matched controls and invalid domains.
- The independent auditor imports neither the producer nor its event-sweep
  module. It directly scans all row/mode scores at each of **2120 states**,
  checking all **2112 score events**, eight operator/score families and all
  sixteen matched cost/risk comparisons.
- All **64** preceding fitted/unit policies occur exactly in the retained
  families after the stated threshold transformation.
- Complete raw states, per-row choices, identities, audit and byte-exact
  reconstructible log are [retained](statistics/2026-12-12-empirical-precision-frontier/README.md).

The producer took 0.52 seconds and 56,376 KiB maximum RSS; the auditor took
2.18 seconds and 50,784 KiB on the hosted CPU. These measure this diagnostic,
not target-chip execution or energy. No local numerical work was performed.

## Interpretation and limits

Separate three questions: does an observation contain useful ordering
information; can a threshold be selected without current labels and transfer
to the intended inputs; and does the resulting local error preserve the
network's required output? The current probe answers a limited version of
the first question. The preceding held-out failure still limits the second;
neither experiment answers the third.

Park any claim of a general benefit from this diagonal metadata over the
source score. Preserve the one narrow advantage and the larger gaps to the
per-row oracle as observations, not reasons for a rescue sweep. Extra
observations require a distinct information capability and a paid cost before
implementation. No model or seed search follows from an unfavorable ordering.

Logical source bits exclude observation work, three candidate residual paths,
metadata preparation/reads, buffering, raw retention, headers, packing, physical
transactions, weight delivery and FP32 returns. Proposed integer modes are not
native FP8 support. This four-operator, two-family, previously inspected corpus
provides no independent confidence, final-network quality, native arithmetic,
physical energy gain or novelty proof.
