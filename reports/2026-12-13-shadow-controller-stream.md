# Deferred controller uncertainty in a closed native matrix stream

The complete program verifies that matching encoded tensors and current
modes can coexist with an unresolved reference statistic. Recovery must retain
its causal inputs. One continuation eventually needs that old reference
observation; another makes it irrelevant without computing it. The result
is a bounded correctness construction and counterexample, not a practical
speedup, hardware-energy result or established novelty claim.

[Complete evidence and reproduction](statistics/2026-12-13-shadow-controller-stream/README.md).
All 432 stages and 55,296 scalar outputs were independently checked with integer
dyadics, including receipt ownership/versions, biased native graphs, query
causes and separate policy/software ledgers. All 28 controls passed.

## Fixed program and legal observations

Each stage is an M=1, K=128, N=128 BF16 matrix product. Reference H uses unfused
FP32 products, 128 ordered additions and a final partial merge. Candidate C
uses four length 32 chains, four ordered chain merges and the same final merge.
A declared nonzero bias is added with a separate FP32 rounding operation.
Products must be exact normal FP32 or zero; overflow is rejected. Conservative
rounding depths are 129/37 without bias and 130/38 with bias. The weighted
allowance includes the absolute bias term, 128 live products, 127 upper tree
additions and outward-rounded coefficients. C does not secretly compute H.

The observer takes the maximum absolute value AFTER nearest-even BF16
conversion. Its stored statistic updates as
`Q16(RN32(RN32(s/2)+RN32(A/2)))`. Inclusive thresholds 0.5 and 2 select mode zero
or one, respectively; the previous mode persists between them. The current
BF16 maximum selects a containing power-of-two scale. Modes select proposed
INT4/INT8 OUTPUT STORAGE, with limits 7/127 and nearest-even codes. They do
not change the BF16 matrix operands or arithmetic graph.

Each trace consumes its OWN preceding decoded output. There is no supplied
reference tensor at later steps. Six histories are retained per branch:
H/adaptive, C/unrepaired, H/fixedINT8, C/fixedINT8, C/eager and C/deferred.
The eager comparator demands a singleton complete-state interval at every
boundary; it is a specified baseline, not an optimal symbolic algorithm.

## An error can survive a numerical data boundary

The initial source has nonzero coordinates
`x[0]=8,x[1]=2^-22,x[4]=-8,x[5]=2,x[6]=2^-7`; all weight columns are one.
H returns FP32 word`40008000`, C returns`40008001`. Their BF16 maxima are 2
and 2+2^-6. Starting from statistic one, mode zero, the updated statistics become
1.5 and 193/128, while both modes remainzero and both encoded outputs decode 2.
The ACTUAL source allowance is below 2^-12: it certifies current data/mode,
but not complete-state equality. This is not a freely supplied tight bound.

The next dense weight 193/32768 produces 193/128 from the decoded 2; encoding
returns 1.5. Two warm stages use weight 1/128 and bias 1/128, again producing
193/128. The two native statistics remain at their distinct fixed values.
The prefix has four stages; two continuations were fixed before execution:

| Continuation | Step 5 | Subsequent effect |
| --- | --- | --- |
| Probe | Weight 53/4096 produces 159/64. H statistic becomes 255/128; unrepaired C becomes 2. | Modes split 0/1. Both encodings decode 2.5. Next weight 1/256 + bias 1/4 produces 1.5 and equal statistic 1.75, but the unequal modes persist. |
| Coalescence | Weight 1/128 produces 1.5. Both statistic endpoints round to 1.5. | The uncertainty disappears before any mode disagreement; its old source is no longer needed. |

Both continuations run 32 stages after the prefix, 36 total. Thirty later
identity-value stages follow the probe/coalescing-statistic pair. In the
coalescence branch all 32 suffix stages use weight 1/128. Equal columns and
literal operands make this a transparent witness, not a representative neural
workload. An optimized reference can exploit that structure too.

A current exact maximum at the probe does NOT correct the unknown previous
statistic. Even equal later statistics need not correct a previously wrong
hysteresis mode. Exact numerical data, complete stored controller state and
current decisions are therefore different recovery obligations.

## Recovery uses owned, bounded causal records

The deferred controller retains an interval containing the reference statistic
while certifying the committed mode and complete encoded data. An exact
observation needs a scalar receipt; an unresolved observation retains its
source row and immutable recipe version. When the current mode is ambiguous,
replay starts at an exact checkpoint and applies ALL intervening native
observer updates. Reference callbacks actually compute H from owned old
inputs; they cannot read the diagnostic H trajectory.

The explicit little-endian wire format has 62 base bytes, 41 per known-maximum
receipt and 296 per unknown-source receipt, including SHA256 fields. The
nominal 512-byte encoded budget reaches a 481-byte peak:62+296+3*41. It is an
encoded recovery transcript, not Python heap, temporary vectors or complete
hardware memory. A 480-byte budget forces recovery before the fourth receipt;
a 62-byte budget forces immediate recovery. Corrupted, reordered or reversioned
records, overwritten aliases and unmodeled dependencies are tested.

At a certified singleton, obsolete history is retired. This is valid only
for the stated contract: no raw-value fanout, hidden statistic-dependent scale,
mode-dependent producer or untracked resource effect. An FP32 observer,
stochastic rounding or other dependencies require a different contract.

| Branch and policy | Reference queries | Trigger / queried source step | Receipt bytes written / read | Peak encoded bytes |
| --- | ---: | --- | ---: | ---: |
| Probe, eager |1|1 /1|0 /0|62|
| Probe, deferred |1|5 /1|419 /419|481|
| Coalescence, eager |1|1 /1|0 /0|62|
| Coalescence, deferred |0|none|419 /0|481|

In the probe branch deferral saves NO total reference work; it adds four
replayed observer updates and retained-record work. In the coalescence branch
it avoids one query relative to this eager baseline, but storing/checking the
history can erase the benefit. The independent audit checks all counters,
including 582 receipt-hash input bytes for deferred probe and 291 for deferred
coalescence. Every corrected trace matches H/adaptive codes, headers and modes;
the reference statistic remains inside its recorded interval throughout.

## Comparison fidelity and prices are distinct from simulator costs

All traces execute 36 common modeled GEMM instructions. In the probe branch,
H/adaptive, eager and deferred use 18,432 logical codebits; unrepaired C/adaptive
uses 34,816; either fixedINT8 trace uses 36,864. The same decoded tensors
therefore do not determine the policy's encoded-data cost. The coalescence
branch has 18,432 adaptive bits in every arithmetic variant.

Let T=36, k=4, J=T-k, w=p8-p4>0, where p4/p8 are DECLARED encoded-interface prices,
o>=0 is an observer-update price and kappa>0 an adaptive setup price. Relative
to fixedINT8, the reference adaptive difference is `D_H=kappa+T*(o-w)`;
unrepaired candidate gives `D_C=kappa+T*o-k*w`. Their comparison bias is
`D_H-D_C=-J*w`. No numeric energy price or hardware ranking is claimed.
Corrected traces restore the reference policy ledger, separately from paid
simulator certificate and recovery work.

The target's 128 FP32 outputs are still 512 bytes per vector; its 256-byte LHS
service and BF16/FP8 geometry are not changed by these logical packet counts.
Conversion, packing, physical memory transactions and decoding require their
own implementation and accounting. CPU/audit operation counts and hosted
durations are not target cycles or energy.

## What the experiment contributes, and what it does not

This closes a specific gap in the earlier [isolated semantic-join pilot](2026-12-13-semantic-joins.md):
actual tensor feedback and evolving controller state, with no free diagnostic
recovery. It establishes both a delayed-decision counterexample and a causal
recovery construction under explicit bounds. It also exposes a negative result:
postponing the same eventual reference query can strictly add recorded work.
No claim follows about prevalence in trained networks, total simulator speed,
optimized reference kernels or a finished dissertation concept.

Interval-first lazy evaluation, retained construction DAGs, exact callbacks,
caching and pruning are established in [Pion/Fabri 2006](https://arxiv.org/html/cs/0608063v1).
Explicit effects, ownership and recovery are established in
[Ringenburg et al. 2015](https://doi.org/10.1145/2694344.2694365); selective precise
reexecution is also a [Rumba 2015](https://doi.org/10.1145/2749469.2750371) baseline.
The numerical mixed invariant and its paid receipts instantiate that apparatus;
a domain-specific useful construction remains possible, but conjunction or
renaming is not a new general theory. The prior negative selective-output and
quantized-prefix timings remain valid.

The next scientific question is which past OBSERVATION PREDICATES are actually
necessary for a future decision, and when they can be certified more cheaply
than recovering the entire native statistic. That requires comparison with
backward predicate transformation and existing lazy/exact methods, explicit
costs and counterexamples. More network/threshold grids alone would not answer it.
