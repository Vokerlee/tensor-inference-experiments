# What limits the saved precision decisions?

The saved-data diagnostic passes its independent replay, but finds little
useful headroom from the tested variance refinements or small ideal spectral
query sets. This is a result about specified decision families on existing
matrix cases, not a rejection of adaptive precision in general.

## Evidence and scope

[Hosted run 48779378070](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48779378070)
completed successfully on immutable source
`8dbd2f383ebd3bc55cc24e87bfb2508abc136112`, retained by tag
`snapshot/saved-headroom-2026-12-11`. The producer covered all 20 original
cases and 1,888 rows: ConvNeXt V2, SANA and LTX. All 12 analytical tests passed;
the separate scalar auditor reproduced every mask and family aggregate,
including 5,845,248 spectral scalar decisions. Original receiver and moment
control counts were preserved exactly, with no added budget slack.

The complete grid contains A4/A6/A8, relative error budgets 0.5%, 1%, 2%
and 5%, risks 0.05, 0.01 and 0.001, and ideal spectral ranks 0 through 128.
Widths denote signed integer grids with power-of-two scales, not FP8 modes.
The reference is the saved FP64 product of the BF16-rounded source and the
fixed reconstructed W8 receiver; this isolates activation quantization and
does not validate BF16 device arithmetic or weight-quantization error.
Neither a network nor a new quantization experiment was executed. A4/A6
packing is not assumed to be available in the target hardware. SANA's K=2880
tail contains 64 valid coordinates, not 256.

Inputs and output are preserved in small hash-bound capsules:

- [Original conditional moments](statistics/2026-12-10-conditional-moments/README.md).
- [Original receiver statistics](statistics/2026-12-10-receiver-witness/README.md).
- [Complete new output, audit and hosted log](statistics/2026-12-11-saved-headroom/README.md).

## Mean error is different from a probability bound

The diagnostic separates the exact conditional mean squared output error
from the zero-variance floor of the declared triangle-based radius. Both
use saved offline quantities. Neither is a free live observation or a
probability guarantee by itself.

At the illustrative 5% budget, the A8 row and whole-cohort counts are:

| Family | Rows | Actual fixed RNE rows | Conditional-MSE rows | Triangle-floor rows | Actual fixed RNE cohorts | Conditional-MSE cohorts | Triangle-floor cohorts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt V2 | 256 | 252 | 241 | 241 | 2/2 | 2/2 | 2/2 |
| SANA | 96 | 96 | 92 | 92 | 6/6 | 6/6 | 6/6 |
| LTX | 1536 | 1416 | 1536 | 1536 | 11/12 | 12/12 | 12/12 |

Triangle versus exact-MSE decisions differ only in two family/grid row cells:
LTX A8 at 1% gives 829 versus 838 rows, and LTX A6 at 5% gives 1063 versus
1065. No whole-cohort decision differs. Thus removing the triangle separation
alone does not explain most missed decisions here. At 5%, LTX A6 has nine
conditional-MSE-feasible cohorts versus eight actual fixed-RNE cohorts, but
the tested probability envelopes admit at most one at risk 0.01. An expected
error contract and a tail-risk contract must not be interchanged.

## Variance-only refinements give little decision improvement

The trace cap replaces the positive variance term by the smaller of the
operator-based and squared-trace expressions, holding the existing mean and
fourth-moment envelope fixed. It changes no row or cohort admission count
anywhere in the full grid.

An additional credit-only diagnostic subtracts an *upper* ceiling on the
available negative fourth-moment correction, then takes a nonnegative floor.
This is deliberately optimistic: its admissions are a ceiling for that
fixed-metadata correction family, not a safe variance upper bound or an
implemented controller. The actual valid group lengths enter this ceiling.

Even this optimistic credit changes no cohort count. The largest row gain in
any individual grid cell is 3 for ConvNeXt V2, 1 for SANA and 14 for LTX.
At A8, 5% and risk 0.01, the strongest numerical-spectral/output-bias oracle
changes ConvNeXt from 11 to 13 accepted rows; SANA remains 27 and LTX 1122.
Those oracle row counts should not be mistaken for measured runtime quality.

Decision: further credit-only hardware implementation with these fixed
mean/fourth-moment summaries has no observed cohort benefit to justify it.
This does not exclude other error laws, materially sharper positive terms,
different task contracts or a different observer.

## Small ideal spectral query sets miss most feasible rows

The screen brackets admission by the exact-arithmetic guard for the top
receiver eigenvector queries, using saved error energies and numerical
spectra. The lower admission count uses the upper guard value; the upper
admission count uses the lower guard value. The full rank curve is retained.
These are information oracles, not executed projections.

At A8 and 5%:

| Family | Actual RNE-feasible rows | Rank 0 admission | Rank 8 admission interval | Rank 32 interval | Rank 64 interval | Rank 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt V2 | 252 | 0 | 11–12 | 48–68 | 142–176 | 252 |
| SANA | 96 | 1 | 6–6 | 23–23 | 43–48 | 96 |
| LTX | 1416 | 57 | 262–322 | 514–526 | 970–985 | 1416 |

At 1% and 2%, rank 8 admits zero A8 rows for all three families, despite
nonzero actual feasible counts. To reach 90% of the actual A8-feasible rows
at 5%, ConvNeXt requires at least rank 92 by the necessary bracket; rank 112
suffices by the other bracket. Both brackets reach that target only at rank
128 for SANA and LTX. This statement concerns this top-query guard and saved
corpus, not every possible observer or probabilistic sketch.

An r-query observer requires length-K projections and their prepared
coefficients, storage, ports and reductions. At r=128 its dense projection
work is comparable to another K-by-128 panel product. No extra receiving
GEMM is assumed affordable. Decision: do not implement a dense top-eigenvector
observer on the expectation that a handful of queries will reproduce the
fixed-RNE gate on these cases.

## Interpretation limits

All true norms, exact means, output biases and spectral query values are
offline research oracles. The eigensolve is numerical, not a certified
enclosure; its raw spectrum and tolerance diagnostics are retained. The
auditor checks SVD consistency and independently replays scalar decisions
conditional on the recorded spectrum. It does not reconstruct raw neural
products from the original weights and activations. The old raw-input audit
is retained separately in the input capsule.

Cohort variance aggregation assumes independent matrix-row draws for this
saved law. It does not establish independence when a source value is reused
through convolution windows or shared branches. Each receiver is one selected
128-column panel; no whole-layer or final-task bound follows.

No negative eigenvalues, zero-reference rows or negative pre-floor credit
values occurred in these cases. Hand-derived tests still cover the relevant
zero, boundary, invalid-risk and tiny-negative diagnostic cases.

The hosted test/producer/auditor commands used approximately 52/59/63 MiB
peak RSS and 0.61/0.55/5.17 seconds wall time. These describe the hosted
validation only; they say nothing about target-chip latency or energy.

The useful distinction is now sharper: fixed-RNE feasibility, mean-law
feasibility and the information needed by a risk-controlled observer are
separate questions. Future comparisons must keep those contracts explicit
instead of changing one while attributing the result to another.
