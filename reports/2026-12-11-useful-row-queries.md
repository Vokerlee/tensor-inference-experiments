# Cached paired row queries: reuse succeeds algebraically, norm caps do not

For the primary cached-query rule, the six saved SANA groups have a normalized
issue index of **1.06522**, against 1 for the reference. All eight RNE cases fail
to accept within their profitable query budget with the available source bounds.
Even the numerical spectral-norm control fails with a free optimal query order.
This identifies bound conservatism as a limiting mechanism, before PE programming
or setup is priced. It does not exclude other error contracts or query axes.

## Executed evidence

[Hosted run 48855486659](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48855486659)
passed at source `c23956d8528cbdad1b0ec399988b8ce19730e60d`, tag
`snapshot/useful-row-positive-ties-2026-12-11`. Seven tests passed without warnings.
The independent implementation replayed 207,360 prefix decisions and 147,456
cost-counter values on 1,408 row/candidate values, including all controls.
The [complete evidence](statistics/2026-12-11-useful-row-queries/) is 449,427 bytes.

Inputs are eight old groups: two ConvNeXt groups with 128 rows and six SANA
groups with 16 selected rows. Each has one fixed nearest candidate and three
fixed finite stochastic candidates. Saved full logical output widths are 192
and 1152 respectively. SANA original M1024 is verified for preparation/program
ownership; only one16-row group has actual saved values. Other groups are not
replicated. Conv original M is unknown and receives no invented amortization.

No new random observation bank, model, inference or parameter download is used.
All candidate/reference products are inherited FP64 research products. This
screen does not establish actual served device arithmetic, native outward
bound evaluation, complete-model quality or energy. A valid real-arithmetic
inequality and its FP64 diagnostic implementation are different evidence.

## Query rule and accounting

For row i, let e_i be squared candidate/reference output error and y_i the
squared reference output norm. Let u_i be an available upper bound on e_i.
For a queried set S, define

`U(S) = sum_queried e_i + sum_unqueried u_i`,
`L(S) = sum_queried y_i`.

A sufficient full-tensor relative Frobenius test is `L>0` and `U<=epsilon²L`.
The algebra follows from nonnegative row-energy decomposition. With simultaneous
valid caps it holds pathwise for any queried set, including adaptive sets;
finite conservative arithmetic is additionally required for an implementation.
There is no source-noise independence assumption in this deterministic identity.

Each query computes and retains BOTH candidate and reference outputs. If the
gate accepts, queried candidate rows are reused and remaining rows run low.
If it rejects, queried reference rows are reused and remaining rows run high.
For M rows, k unique queries and low/high issue ratio lambda, ideal main-product
issue prices are `lambda+k/M` on acceptance and `1+lambda*k/M` on rejection.
Thus k/M must be strictly below 1-lambda even before other costs.

Primary: RNE,5% tolerance, actual-residual/integer-L1 cap, descending source-row
norm order, queried-only denominator, one fixed batch of ceil(M/8) rows. The
batch is selected before its outputs are observed. Controls use1, ceil(M/8),
ceil(M/4), and the largest strictly profitable query count. For Conv these are
1/16/32/63; for SANA1/2/4/7. Both denominator controls, all four tolerances,
four candidates, six cap types and three orders remain in the capsule.

Fixed batches matter: a free sequence of adaptively selected single-row queries
would repeatedly program weights through all K. Such programming is not removed
by saving the arithmetic query count. Complete prefixes are diagnostic controls;
the priced implementation uses one predeclared batch, then one completion.

## Separate the information sources

Six cap controls are retained:

| Cap | Information and status |
|---|---|
| Range/integer-L1 | Quantizer step and exact algebraic W8 code/scale metadata; loose |
| Residual/integer-L1 | Current source residual norm and the same weight bound |
| Residual/Gershgorin | Tighter legacy weight metadata; FP64, no new outward certificate |
| Residual/spectral | Numerical operator norm; unpaid spectral control |
| Maximum error | Maximum of all actual output row errors; unpaid output oracle |
| Exact row error | Every true row error already known; unpaid output oracle |

The integer metadata bound uses `||W||2² <= ||W||1 ||W||inf`. Authenticated
integer column-L1 maximum and K256 scales supply an exact rational upper bound;
source norms and all gates still use diagnostic FP64 arithmetic. This algebraic
metadata witness does not make the entire finite gate certified. The experiment
checks every cap against the observed data but does not replace a runtime proof
with that empirical check.

Orders are capture order, descending current source norm and an unpaid true-
query-gain oracle. A separate free full-reference denominator control isolates
how much of a rejection comes from observing only part of the denominator.
None of the oracle products or metadata is silently made free in a deployment.

For fixed epsilon the certification slack is

`epsilon² L(S)-U(S) = -sum_i u_i + sum_queried (u_i-e_i+epsilon² y_i)`.

Every revealed term is nonnegative on the valid-cap event. With equal row query
cost, sorting these true terms gives the best cardinality oracle: no other
size-k set has a larger slack. On equal gains the order prefers a row with
positive reference energy: a zero-denominator prefix cannot certify even when
its slack is zero. A two-row counterexample is an explicit regression test.
This elementary ordering fact is also checked
against exhaustive subsets in a small test. It is not a new theorem or a
runtime query-ranking algorithm, since the true terms require paid outputs.

## What the actual screen excludes

At5% tolerance, minimum certified query counts in source-norm order are:

| Group | Profitable maximum | Gershgorin | Spectral control | Exact-error oracle |
|---|---:|---:|---:|---:|
| Conv00 |63|115|95|28|
| Conv01 |63|119|100|19|
| SANA02 |7|14|10|1|
| SANA03 |7|16|12|3|
| SANA04 |7|16|16|5|
| SANA05 |7|14|9|1|
| SANA06 |7|16|13|3|
| SANA07 |7|16|15|2|

The numerical spectral control also rejects at the profitable cutoff in the
optimal true-gain order on every RNE case. Because the slack is monotone and
that order maximizes it for each cardinality, rearranging the same row queries
cannot rescue this cap in the tested issue window. This statement concerns
the saved FP64 control, not an exhaustive theorem for other networks or an
outward-certified exact spectral norm.

Giving the full reference norm for free still does not rescue the cheap caps;
the spectral control accepts only SANA02/05 at the largest7-row batch. With
actual queried denominators, even those two cases fail within the window.
This separates denominator acquisition from the coarser numerator cap.

Output-oracle controls retain a larger arithmetic opportunity: the unweighted
SANA exact-error control costs 0.85598 with two source-ranked queries, and 0.83152
with four. The maximum-error control costs 0.95109 with four. These are unpaid
oracle opportunities, not implemented useful algorithms. They show that actual
output errors are small enough while the cheap directional information is
insufficient for this certificate.

## Hardware cost and capacity

The weight-stationary scenario performs two paired-query weight passes and
then completes accepted/rejected groups. Relative to one full-call reference
weight pass, this owns two extra BF16-view passes in a homogeneous call and
up to three in a mixed call. The original weights are reused across M; no
artificial per-group baseline reload is introduced. Unknown other groups give
conditional lower/upper scenarios, not a measured whole-call mixture.

For SANA, extra PE programming is 207,360–311,040 bytes per allocated16-row group.
At program-byte price w0.1 relative to one LHS byte, the exact-error two-query
oracle costs 0.88043–0.89266 before setup and vector prices; at w1 it costs
1.10054–1.22283. This is still an oracle, and w is a sensitivity rather than a
measured RHS rate. The primary non-oracle rule is already unprofitable at w0.
All setup sensitivities and separate source/return counters are preserved.

A fixed query batch is completed across the original groups, queried outputs
spill panel by panel into 64MiB general on-chip memory, then remaining groups
run in high/low format batches. Shared argument staging and per-panel result
storage satisfy the stated 2MiB limits for all four query batches. The capsule
records each reservation. Capacity is a loop/buffer witness, not a bank-port
or exact-cycle schedule. LHS issues are 256 bytes and returns128 FP32 scalars.
Query counterpart work, all-source quantization/norm work, Q writes, source
staging, extra weight programming and setup remain distinct components.

## Prior work and interpretation

The [earlier selective-reference prototype](2026-11-24-selective-reference.md)
computes a complete fast product, accepts BF16 rounding cells and repairs
unresolved scalar outputs against a specified finite reference. This screen
queries partial paired outputs before completing a tensor and allows a global
approximation tolerance. That distinction alone establishes neither novelty nor
improvement; the old negative complete-cost results remain relevant.

[CoMPAQt](https://doi.org/10.1145/3763118) already provides confidence-based
precision refinement using prepared classification bounds.
[Bootstrap matrix-error estimation](https://jmlr.org/beta/papers/v20/17-451.html)
is also established prior; its randomness and approximation contract are not
a direct certificate for arbitrary deterministic quantization error. Both were
already present in the central literature; the search created no duplicates.

This test rejects further tuning of these isotropic row-cap variants in the
recorded regime. A stronger mechanism would need different information, a
different error contract, or a more favorable observation/work schedule. The
result supports investigating query granularity jointly with memory/weight
reuse, rather than counting queried rows alone. No energy saving or new PhD
algorithm is claimed from an oracle control.

## Reproduction

Run the bounded hosted mode `useful_rows` at the immutable source SHA. Exact
NumPy/test pins come from their owning requirements. All parent capsule hashes
and source identities are recorded. No transient-weight cache is used. Hosted
producer/auditor times 0.71/2.18 s and peak RSS 82,096/84,132 KiB describe reproduction
only; no local numerical job, package/model download or artifact upload ran.

The original run48852894702 also passed. The final run adds the positive-
reference tie rule and its boundary test. All eight numerical case NPZ files
are byte-identical between runs; the observed result is unchanged. Earlier
source, evidence and log remain reproducible through the preceding Git revision.
