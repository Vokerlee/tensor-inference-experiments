# Large removable fractions of a small correction tail yield little total work reduction

Even an unavailable, reference-informed omission oracle does not make the old
Wan residual-moment correction a strong array-work optimization. Many tail
blocks can be omitted at unchanged local error, but their saved issue counts
are small relative to the main convolution. The selected results also almost
always remain worse than the archived uniform-5-bit control. Park this particular
late-tail scheme before preparing another controller or full model campaign.
This finding excludes neither other correction designs nor early decisions
that remove the main computation or operand movement.

## Population and question

Reuse **all 18 archived layers on each of two Wan clips**, bear and vtest:
36 records, the five existing ones/weight-sign/principal1/principal2/principal4
bases, and ranks 1/1/1/2/4. These are the earlier A4-source/W7 moment experiments,
not the newer ConvNeXt/SANA A8 finite-correction population. Each preserved error
array has shape `[2,8,N]`: errors induced by two historical input frames on
two future output planes, at eight sampled spatial positions. They are not
full-layer or final-video errors. N is 256, 512 or 1024, with no N128 tail.

The original corrected and uncorrected receiving errors use the same old
reference and inputs. There is no new source capture, weight retrieval,
receiving multiplication, factor preparation, calibration or random draw.
Input NPZ containers total 22,649,006 bytes. Existing coefficient factors B
and complete reference/candidate outputs are absent; no latent-Gram or live
preprojection gate is fabricated from them.

For each fixed correction, choose either its corrected or its raw stored
error on each disjoint output unit. Test N128 panels and whole N-vectors
separately. If raw and corrected squared errors in unit i are r_i and c_i,
omission changes the total squared error by d_i=r_i-c_i. An oracle mask S
must satisfy

```text
sum(c_i) + sum over i in S of d_i <= (1 + eta) * sum(c_i),
eta in {0, 0.01, 0.05, 0.10}.
```

The budget concerns **SSE relative to always-corrected SSE**, not a relative
L2 error tolerance, fidelity to a changed reference, or final-task quality.
Negative d_i is retained: omitting a harmful correction supplies error credit.
The oracle sees reference errors that a runtime policy would not have.

## Cost and exact optimization

Let Cg be the number of source-channel groups of 128, r the fixed rank and
P=N/128. The correction reduction dimensions are R0=18*Cg*r and R1=9*Cg*r:
two historical 3x3 taps affect the first future plane, one the second.
Two distinct hypothetical mappings are optimized independently:

* BF16 K128/N128 array: an N128 panel costs ceil(Rt/128) LHS vector issues.
* Vector epilogue: a panel costs Rt scalar-times-128-vector FMA steps.

A whole-N unit costs P times its panel cost. These units are neither measured
chip cycles nor energy. Coefficient encoding, finite arithmetic, programming,
fill/drain, reuse, physical ports and memory traffic remain unpriced.
The input projections, moment codes and reads are already paid and are never
credited as savings. Overlapping convolution windows prevent inferring a
producer-cell mask from independently omitted output panels.

Each temporal cohort has constant unit cost. Sorting d_i within the two
cohorts and enumerating both prefix counts gives an exact omission optimum.
Ties prefer lower total error, then the smaller numeric mask. An independent
auditor uses cost-indexed dynamic programming, rather than prefix enumeration.
Producer SSE uses reduced integer ratios; auditor SSE decodes IEEE binary64
words directly. Both operate on an exact integer lattice for the **stored
FP64 numbers**, not on an asserted exact mathematical neural-network error.

For context only, price the regular main 3x3x3 convolution with K=27*128*Cg
and the 16 actually sampled output vectors. Do not pad M to 128. Main issue
proxies are 16*27*Cg*P for BF16 K128, or 16*ceil(27*Cg/2)*P for a **proposed**
K256 mode. A zero-prefix main-plus-full-tail denominator is deliberately
optimistic. A separately recorded 144*Cg materialized-prefix issue scenario
does not identify the deduplicated physical producer cost. No issue fraction
is transferred into a latency/energy claim or evidence of native integer support.

## Results with no permitted increase in corrected SSE

Each row aggregates all 18 layers of its clip using the N128 panel oracle and
array mapping. Tail fractions weight actual proposed tail issues. The last
two columns divide saved issues by main plus full-tail issues, without a
prefix or gate cost. Percentages are rounded; every exact mask and SSE is kept.

| Clip | Basis | Tail omitted | Main + tail, K128 | Main + tail, proposed K256 |
|---|---|---:|---:|---:|
| bear | ones | 74.83% | 0.577% | 1.146% |
| bear | weight-sign | 60.51% | 0.467% | 0.927% |
| bear | principal1 | 48.92% | 0.377% | 0.749% |
| bear | principal2 | 27.71% | 0.335% | 0.661% |
| bear | principal4 | 15.20% | 0.293% | 0.575% |
| vtest | ones | 68.75% | 0.530% | 1.053% |
| vtest | weight-sign | 73.13% | 0.564% | 1.120% |
| vtest | principal1 | 59.32% | 0.458% | 0.908% |
| vtest | principal2 | 35.80% | 0.432% | 0.855% |
| vtest | principal4 | 19.33% | 0.373% | 0.731% |

Allowing +1% SSE raises the corresponding saved main-plus-tail fractions to
0.516–0.722% with BF16 K128, or 1.025–1.417% with the proposed K256 main path.
The rank-4 tail omitted fractions are then 31.14% bear and 37.48% vtest.
A large percentage of an auxiliary branch is therefore not a large whole
operation opportunity. Even these fractions assume free decisions and omit
prefix/metadata/encoding/scheduling costs.

All eta=0 panel/array selections are no worse than raw A4. Nevertheless, none
of the three rank-1 bases reaches the uniform5 error in any layer of either
clip. Principal2/principal4 each reach it in only one bear layer and no vtest
layer. No eta=0 panel/array selection reaches uniform6 or uniform8. The same
uniform5 counts hold at eta=0.01. The old uniform formats and headers remain
controls, not assumed native formats. Tail omission leaves the full moment
payload unchanged; its overhead must still be compared with the uniform path.

Whole-call omission alone removes no work for principal1/2/4 at eta=0. The
finer oracle often finds removable panels, so whole-call rejection would
understate local opportunity. But the recovered work is still small on the
declared main-plus-tail proxy. Whole-N, vector mapping, all four budgets,
all harmful/zero cases and matched uniform errors remain in the evidence;
no single threshold, rank or layer is promoted to the aggregate result.

## Reproducibility and implication

[Run 48963281911](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48963281911),
job 150597223009, succeeded at source
`3620ef5c45217d51c516296bc3e680f85d70d3c4`. Three tests include finite exhaustive
subset comparisons, negative error credit, zero budget, deterministic ties,
exact binary64 SSE and array-padding anchors. The independent audit checks all
36 input identities, 180 basis cases and **2880 oracle decisions**. Both
producer and auditor stay below 75 MiB observed resident memory on the hosted
runner; their CPU/wall duration is not target-device performance. The run
uses owning dependency pins and downloads no model or parameter file.

The useful methodological result is a two-part screening requirement: test
which future work a decision can remove, then normalize by the larger
operation and compare an ordinary stronger representation at matched quality.
Here both checks argue against developing this late-tail scheme further.
They do not establish that the screening principle is new, prove an energy
lower bound, or settle adaptive numerical computation as a research direction.

The [complete evidence](statistics/2026-12-12-optional-tail-oracle/README.md)
retains the input provenance, exact SSE tables, costs, selected masks,
independent summaries and losslessly reconstructible execution log.
