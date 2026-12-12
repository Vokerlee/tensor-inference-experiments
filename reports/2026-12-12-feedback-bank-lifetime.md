# Feedback-safe bank reuse has a substantial confidence and forced-tail cost

A bounded-feedback policy can justify keeping one prepared observer across
multiple invocations, but setup amortization alone overstates its benefit.
The saved-group comparison loses admissions after matching the full-lifetime
risk. With20 invocations of64 groups, allowing four HIGH rejections disables
the existing63-direction confidence table entirely. Allowing one rejection
retains the fresh-bank threshold, but forces HIGH for the rest of the lifetime
after that first rejection. No practical energy or whole-policy gain is shown.

## Executed evidence

[Run48910572433](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48910572433)
passed20 tests at`bd1cfa3d9dcfdb65263c7a80c238694424b5d29e`.
Independent replay checked72 finite tree domains,46,080 native scalar decisions,
92,160 scalar words,25 distinct confidence descriptors, all conditional work
arrays and their six-case means. Forced-tail and hidden-feedback mutations
were retained rather than filtered out.

[Complete evidence](statistics/2026-12-12-feedback-bank-lifetime/) retains every
finite trace, cohort/budget count, confidence table, acceptance/threshold array,
conditional resource array, independent audit and exactly reconstructible log.
Capsule57,267 bytes, SHA-256
`7ac80490711482ecf0c2634854b348ba595c9214ed872d7e446de27b9b23135c`.
Report SHA-256:
`b7b74160f83730ffe90e9d0a99de32e1033c7717eedc6259dc1177f46ab1c76a`.
No numerical attempt failed. No model, source tensor, weight or sign bank was
downloaded or regenerated. Producer9.65s/65,584KiB RSS and auditor5.43s/65,392KiB
are bounded hosted-CPU reproducibility measurements, not chip timing.

## State and risk semantics

Fix L invocations, G group decisions per invocation and a rejection budget B.
After the Bth HIGH rejection, stop querying the bank and force HIGH for the
remainder. For B=0 the bank is disabled from the beginning. All external inputs,
weights and other randomness are independent of this bank. Only binary mode
decisions may affect future semantic state; real observer scores cannot also
change scales or hidden controller state.

Assume all source/candidate inputs of one invocation are fixed before its
first observer answer. Current group decisions then do not change the remaining
query targets of that invocation, while all G bits can affect the next one.
The number of possible distinct query targets is bounded by

`V(L,G,B) = G * sum_(t=0..L-1) sum_(k=0..min(B-1,G*t)) binom(G*t,k)`.

Each fixed target has the existing fixed-input error guarantee; a finite union
over these targets handles feedback without claiming independence after reuse.
This is a specialization of known bounded-computation-path methods, not a new
general robustness theorem. It relies on the stated forced tail and state rules.

For total local-event risk alpha=1/100, fresh independent per-invocation banks
use per-group risk`alpha/(G*L)`. Reuse requires`alpha/V`. Comparing reuse at full
lifetime risk against fresh banks at only the old per-invocation risk alpha
would be unfair. One invocation is not one feedback bit when G=64.

The finite audit explicitly enumerates all L1..4/G1..3/B0..LG trees. A separate
eight-seed abstract controller reveals three seed bits then selects a final
unsafe target. Every fixed final target fails on only one seed, yet unrestricted
adaptive reuse fails on all eight. A hidden-seed-state mutation also defeats
the binary-path accounting. These are exact premise tests, not neural networks
or native Rademacher implementations.

## Confidence at64 groups per invocation

The existing table uses63 sign directions and a dyadic threshold c. Smaller c
requires a larger observed-error multiplier. Fresh and reused policies below
share the same full-lifetime risk; the rejection budget applies to group queries.

| L | B | Reuse targets V | Fresh c | Reuse c |
|---:|---:|---:|---:|---:|
|1|1|64|20.261719|20.261719|
|2|1|128|18.843750|18.843750|
|4|1|256|17.496094|17.496094|
|8|1|512|16.218750|16.218750|
|20|1|1280|14.636719|14.636719|
|20|2|779520|14.636719|5.871094|
|20|4|100943566080|14.636719|Disabled|

All15 prespecified lifetime/budget combinations, both preparation orientations,
all four old tolerances and16 old banks remain in the evidence. No budget or
sign seed was fitted to improve these results.

## Conditional saved-group opportunity, not a trajectory

Three controls use unchanged observed products and radii: the older BF16-source
observer/full-norm bridge, exact-plane INT8 with the count-refined cheap bridge,
and exact-plane INT8/full-norm bridge. They use the same fixed candidate/receiver.

The following means describe array work **if these saved groups are queried**,
with row-oriented setup divided by the declared lifetime for reuse. They omit
actual forced-tail placement and are neither a complete policy cost nor a lower
bound on it. A HIGH tail can skip the LOW candidate and query work, so it need
not increase every resource component.

| L, B | BF16 fresh | BF16 reused | Exact INT8 cheap fresh | Exact INT8 cheap reused |
|---|---:|---:|---:|---:|
|1,1|0.996457|0.996457|1.141234|1.141234|
|2,1|1.069374|1.038612|1.141234|1.110472|
|4,1|1.173540|1.127398|1.141234|1.095091|
|8,1|1.194374|1.140541|1.151650|1.097817|
|20,1|1.194374|1.135926|1.172484|1.114036|
|20,2|1.194374|1.302593|1.172484|1.249453|

For L20/B4 the reused table is disabled before candidate/query/setup work;
its configured array scenario is HIGH-only. This is a safe bypass in the
specified local reference contract, not a successful low-precision controller.

Each SANA capture is one actual16-row group of an M1024 invocation. The other
63 groups and subsequent invocations are unmeasured and are not cloned.
ConvNeXt full invocation sizes are unknown (`full_rows=null`); G=1 there is
only a captured128-row normalization unit. Some amortized INT8 geometry becomes
conditionally enabled; that does not establish a real ConvNeXt lifetime or
whole-invocation guarantee. No complete-model quality result is claimed.

## Physical accounting and consequence

Conditional arrays retain BF16 K128 and proposed INT8 K256 issues,128 output
columns,256-byte LHS transfers,128 FP32 returns and conservative2-byte RHS
programming intervals. Row and column preparation costs remain distinct.
The same risk and quality contract is used for fresh/reused comparisons.

These are only array-work/traffic scenarios. Scalar reductions, source encoding,
prepared encoding, bank lifetime residency or reloads, ports, RNG assumptions
and actual forced-tail frequency remain necessary for complete cost. They are
not credited as free or silently folded into energy.64MiB general memory is
on-chip; shared2MiB argument and2MiB result arenas need a real lifetime schedule.

Park this particular fixed-bank/rejection-budget policy as a ready optimization
for the tested strict contract. The semantic construction is valid under its
assumptions, but more permissive budgets impose severe confidence penalties;
B=1 forces an aggressive HIGH tail. Other feedback restrictions, error laws,
quality contracts or observer families are not ruled out. Further work needs
one of those concrete changes, not another setup-amortization multiplier.
