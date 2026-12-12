# Can an observation-only random sampler justify a full low-precision trial?

The proposed fixed-trace sampler has a restrictive opportunity ceiling on the
saved product tapes. At p8 and a 5% local relative budget, at most 5/6 of cases
could pass the selected confidence gate even with an ideal observer and a free
acceptance bonus for every zero-reference case. In the specified serial
full-trial/fallback protocol, a low/high cost ratio of at least 5/6 therefore
precludes a saving before any observer cost. This is a conditional exclusion,
not an accelerator energy measurement or a general limit on random observers.

## Mechanism and necessary test

Useful arithmetic remains the parent's deterministic RNE accumulation, with
p=8/11/16 significant bits and full E8 range. This is accumulation of the
same supplied binary32 terms, not activation/weight quantization or a complete
FMA. The finite reference is the parent's ordered p24 sum.

At update i, let h_i be the rounding unit and r_i the discarded fraction.
Observe t=2 leading discarded bits and write
`r_i = v_i/4 + theta_i/4`, with `v_i=floor(4*r_i)` and `0<=theta_i<1`.
Sample residual bit j with probability `2^-j`, for j=1,...,8; remaining
probability returns zero. This defines a possible error estimator while
leaving the useful RNE result unchanged. It needs extra random-bit access,
generation, routing and state; GRS alone does not provide the selected bit.

An update whose sticky-after-two-bits is zero needs no sample. For the other
updates define `c_i=h_i/4`, squared range sum `S=sum(c_i^2)` and finite-tail
bias allowance `b=sum(c_i)/256`. S is not the actual estimator variance.
Independent observer coins along a fixed useful trace give the ordinary
Hoeffding radius `sqrt(log(2000)*S/2)` at `alpha=1/1000`, plus b.
Let q be the final candidate and B the parent's finite-reference allowance.
Even an ideal sampled center equal to zero cannot pass the chosen relative
gate unless

```text
q != 0,
T = epsilon*abs(q)/(1+epsilon) - B - b >= 0,
T^2 >= log(2000)*S/2.
```

The experiment deliberately weakens the last test to `T^2 >= 7*S/2`, since
`7 < log(2000)`. Passing is merely a necessary opportunity, not an actual
certificate or achieved sampling coverage. No random draws were performed.
Future finite monitor arithmetic can only require additional error/cost
accounting. Changing useful precision based on the coins during the pass
would require another proof; the fixed-trace bound does not cover that case.

## Complete opportunity counts

All 144 rows per mode are retained. The table counts only possible nonzero
candidate gates, before realizing an estimator center. Each mode also has 24
zero-reference cases; these are not relative-error certifications.

| Significant bits | 0.5% budget | 1% | 2% | 5% |
|---|---:|---:|---:|---:|
| p8 | 24 | 24 | 43 | 96 |
| p11 | 66 | 99 | 112 | 120 |
| p16 | 104 | 111 | 118 | 120 |

For p8, granting all 24 zero-reference cases free acceptance yields upper
fractions `1/3, 1/3, 67/144, 5/6` for the four budgets. This is an explicitly
optimistic oracle bonus, not a deployed zero-case test. No true reference,
actual-safe label or oracle bonus is supplied to the proposed runtime gate.

For comparison, ordinary deterministic GRS certifies only `24,24,24,33` p8
rows, and an additional eight discarded bits certify `34,50,74,105`. Actual
safe nonzero p8 counts are `51,63,82,108`. These are distinct controls; a
necessary statistical ceiling must not be reported as achieved coverage.
The parent also shows static p11 already meets 2% and 5% on all 120 nonzero
reference rows, with exact agreement on its zero-reference cases.

## Cost implication and stop decision

Let C_L and C_H be the complete costs of low and high passes, C_O the extra
observer cost, and a the acceptance fraction. For serial whole-trial fallback,

```text
C_adaptive = C_L + C_O + (1-a)*C_H.
Saving requires (C_L+C_O)/C_H < a.
```

At p8/5%, the necessary screen gives `a<=5/6`, even with the free zero bonus.
Thus `C_L/C_H>=5/6` excludes a saving for this protocol and workload at that
budget; tighter budgets have smaller ceilings. No physical cost ratio follows
from significant-bit counts, scalar storage widths or hosted CPU durations.
Partial replay, overlap, another confidence method or a different workload
requires its own analysis. Scalar rows are not complete N128 array cohorts.

Do not prioritize a finite-state implementation of this sampler on these
results. A materially different cost regime or mechanism is needed first.
The general lesson is to test observation opportunity against the best fixed
mode and fallback cost before implementing a monitor. This is standard
decision-cost reasoning applied to explicit arithmetic observations, not a
claim of a new general theorem. Compensated/direct integer/BFP accumulation
are mandatory alternatives; an informative monitor alone is insufficient.

## Evidence and validation history

- [Successful hosted run 48938767096](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48938767096), job150518384392, source `70d88bd6c7864f9362d810e8387c411c5abd7cec`.
- Four tests and independent integer-lattice verification of all 432 trajectories and 1728 necessary decisions; all summaries and source/parent hashes checked. The auditor also evaluates log2000 at 50 decimal digits.
- [First run 48938686594](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48938686594) failed at test collection because the test omitted its scripts import path. The path was fixed in a separate commit; no numerical diagnostic had executed in the failed run. Its full logs are retained.
- [Complete evidence](statistics/2026-12-12-random-observer-ceiling/README.md): all per-row quantities/decisions, audit, immutable parent references, failed logs and exact lossless-deduplicated successful log. No new models, weights, captures, arithmetic trajectories, products or random samples.

These are mathematical scalar-trace diagnostics, not network-quality,
physical-monitor, native-matmul, accelerator-timing, energy or novelty evidence.
