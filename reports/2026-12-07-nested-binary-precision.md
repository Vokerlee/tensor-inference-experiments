# One shared binary encoder exposes a quality/work tradeoff

One current-row source representation now supplies exact8/9-bit binary-grid
queries without two FP32 normalization encoders. On48 frozen decoder operators,
the S4 variant has lower pooled error than arbitrary-scale S4, but improves
only6 individual operators and spends more sparse repair work. Binary S8
has higher error on every operator. Keep both results: this is a frontend
candidate with mixed quality, not a replacement for the existing hybrid.

## Executed mechanism and established components

For each current post-F2 K group, choose the smallest admitted binary step
Sf=2^E such that254 Sf covers the absolute maximum. The coarse step is2 Sf.
One extended round-to-odd carrier j=RTO(4x/Sf) has magnitude at most1016 and
fits signed11 bits. Independent nearest-even shifts by two and three bits
produce the fine and coarse codes. Rounding the fine code again is incorrect
at some coarse boundaries; tests preserve a concrete counterexample.

Fine codes fit[-254,254], coarse codes[-127,127]. Existing global S4/S8 rules
choose fine only when its HIGH degree is positive and within the limit;
otherwise coarse is used. There is one LOW I8 receiving row plus sparse HIGH
weight-row corrections, without a HIGH matrix pass or affine offset. No label,
calibration set or extra receiving product selects precision. Both integer
queries execute in the reference; both candidate arrays remain materialized.

Binary scales, residual precision and round-to-odd are established components.
[Shared microexponents](https://arxiv.org/abs/2302.08007) already include
hardware-selected scales and direct casting. This experiment tests a specific
shared-source/repair combination; it does not introduce those principles.

## Quality and correction work

The same48 bound source operators cover24 decoder layer sites on two prior
captures. Arbitrary-scale8/S4/S8 controls are actually replayed and match old
output/metric/count identities. Zero-point8 and the current-range hybrid are
hash-bound inherited comparisons on these same frozen sources. None of these
local outputs is propagated through a new complete network trajectory here.

| Policy | Pooled output SSE, capture0 /1 (millions) | Sparse128-component steps, capture0 /1 |
|---|---:|---:|
| Arbitrary symmetric8 | 25.515 /19.183 | 0 /0 |
| Arbitrary S4 | 25.154 /18.658 | 81294 /83366 |
| Arbitrary S8 | 15.137 /12.246 | 258338 /265343 |
| Binary symmetric8 | 41.705 /32.763 | 0 /0 |
| Binary S4 | 19.726 /15.502 | 142032 /145149 |
| Binary S8 | 19.081 /14.757 | 253113 /255583 |
| Zero-point8, inherited | 19.943 /15.474 | 0 /0 |
| Hybrid S4/gain1, inherited | 19.843 /15.307 | 81294 /83366 |

Every case issues110912 LOW vectors per capture. Binary S4 reduces combined
SSE19.59% relative to arbitrary S4 while increasing sparse steps74.41%.
It improves only3 of24 operators per capture. The pooled reduction is dominated
by a few large-error operators; it is not a robust per-operator improvement.
Binary S8 reduces repair steps only2.86% and raises combined SSE23.57%, losing
all48 individual comparisons. Binary symmetric8 also loses substantially.

Binary S4's pooled error is close to the inherited hybrid: slightly lower on
capture0 and higher on capture1. It removes78465/77979 offset vectors while
adding60738/61783 sparse steps. In an isolated linear correction-cost model,
that exchange helps only if an offset costs more than0.7741/0.7923 sparse-step
units, respectively. This is a discriminator, not measured speed or energy;
quality matching, frontend, ports, lifetime and service bursts remain unpaid.
Do not silently treat an offset multiply and a shift/sign-add as identical.

## What one source representation does and does not save

Across both captures, one preparation decodes17891328 source values and
performs35782656 integer queries. A K256 carrier would occupy352 packed bytes
plus exponent metadata. The reference actually uses512 carrier bytes and
full INT32 candidate arrays. Its observer/exponent selection uses NumPy;
these logical counts are not a synthesized single-pass pipeline or one-cycle
throughput guarantee. A direct binary8-only control could omit the fine query.

The admitted exponent domain is[-125,120]; tiny rows can underflow on the
minimum grid and near-overflow rows are rejected. This is an explicit numerical
contract, not universal FP32 coverage. Source retention until range selection,
carrier writes/reads, output packing, shifts and control must all be charged.
Post-transform source coding still retains upstream BF16 activations and does
not establish reduced GENERAL traffic. Proposed INT8 execution is not confirmed
native support on the target array.

## Validation and next discriminator

All data and weak controls are in the [capsule](statistics/2026-12-07-nested-binary-precision/README.md).
Forty-seven affected tests pass, including every relevant midpoint/FP32 neighbor,
finite BF16-pattern queries, zero/tail cases and false exponent/work rejection.
The independent audit directly rounds each binary source, reconstructs the
selection/work, evaluates exact dense integer receiving products offline and
matches every binary final output and regional error. It revisits53.67M source
values across policies and106.17M integer intermediate outputs.

Retain binary S8 as a negative quality result; do not tune another degree sweep.
Binary S4 justifies a small fresh-network comparison against the stronger affine
and hybrid controls because it trades offsets and duplicate FP normalization
for more sparse work. That test must precede any practical-benefit claim.
A finer shared microfactor grid is another established-format variant, with
larger carrier and nontrivial integer-query costs; it is not an automatic win.
