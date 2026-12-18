# Transfer of the early-hint activation capacity advantage

Freeze the concrete one-bit policy and its two placements from the
[release experiment](../2026-12-18-shared-activation-hint-release),
at reveal after ten groups and streamed decode. Freeze the best
fixed placement at minimum peak from the same original cohort.
Evaluate them without refitting on eight disjoint 48-row cohorts
from the same versioned 9,216-row learned ConvNeXt V2 panel.
Each cohort shifts the original evenly spaced index set by its
declared cyclic offset. All sampled indices are distinct across
cohorts. This tests within-capture transfer, not independent images
or a population frequency.

Hold the inherited seven late row supports and relative weight-gradient
tolerance 1/128. The concrete bit continues to indicate whether group 0
belongs to the support. Test both the prior quadratic loss and a distinct
adjacent-channel contrast loss, with fixed incoming gradients from the
exact forward. In the contrast loss each adjacent output pair contributes
half the squared difference. Its derivative has opposite signed
components. This changes the actual late GEMM without changing the
early learned FC2, storage choices, source order, shape or arena.
Neither loss is a native training trace.

Compare the frozen placements with the minimum feasible fixed placement
for each held-out cohort. For the one-bit method enumerate all safe
pairs up to four exact groups, under the same arena, release boundary
and transition model. To control for the four-group quota, separately enumerate
any safe pair that can improve on the best fixed placement
within the same byte arena, with any exact-group count.
Also find any common pair or fixed placement that passes
all held-out cohorts for a given loss. The common oracle may use
all held-out operands offline; it establishes a finite-sample upper
control for what a frozen placement can do, not a practical fitting
claim. A further intersection tests a single common policy across
both losses without an additional receiver-identity bit. Report feasibility and strict memory advantages separately.

## Results

The baseline cohort reproduces the original minimum peaks and
both frozen placements pass all seven queries there. On the
eight held cohorts the original placement does not transfer:

| Outcome on held cohorts | Original loss | Contrast loss |
| --- | ---: | ---: |
| Frozen hint, passing queries out of 56 | 40 | 41 |
| Frozen fixed placement, passing queries out of 56 | 40 | 40 |
| Cohorts with all queries passing, either frozen policy separately | 1/8 | 1/8 |
| Reoptimized hint fits 49,344 B with at most four exact groups | 1/8 | 1/8 |
| Reoptimized fixed policy fits 49,344 B | 0/8 | 0/8 |
| Lower peak than fixed, at most four exact groups per action | 2/8 | 2/8 |
| Lower peak than fixed, any exact-group count under equal arena | 6/8 | 6/8 |

The one-bit capacity opportunity is broader than the transferred
action mapping. The equal-arena search prunes an action only when
its peak on its own already prevents strict improvement. Reserving
its union with another action cannot lower that peak with the same
ingress and out-of-place packing order.

Searching for one codebook across all eight held cohorts gives:

| Query family known to the optimizer | Minimum common fixed peak, B | Minimum common one-bit peak, B | Fixed / one-bit serial ticks at these peaks |
| --- | ---: | ---: | ---: |
| Original loss | 58,488 | 52,392 | 5,818 / 6,302 |
| Contrast loss | 58,488 | 55,440 | 5,818 / 6,060 |
| Both losses, no receiver-identity bit | 58,488 | 55,440 | 5,818 / 6,060 |

No common codebook exists with at most four exact groups per
action. The two-loss codebook uses six per action:
groups `{0,1,2,4,5,11}` when the support contains group 0 and
`{2,4,5,8,9,11}` otherwise, with zero-based group indices.
It covers all 112 cohort/query/loss combinations, saves 3,048
bytes of peak versus the strongest common fixed placement, and
costs 242 more modeled ticks. The optimizer acquired the common
codebook with hindsight over the held set. Deploying a frozen
rule would need validation on another capture with no refitting,
and the hint must be known by the tenth group. This experiment
does not measure prediction or native production of that bit,
and does not establish a population failure rate or speedup.

Run from repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-shared-activation-hint-transfer/replay.py --output /tmp/shared-activation-hint-transfer.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50321996273)
checked exact source indices, the contrast derivative control
and the inherited reference cohort. The two preceding runs
completed and agree on the comparisons they share.
[Evidence](evidence.zip) contains the indices and the cohort and
common frontiers. The [hosted log](hosted-log.json.gz) preserves
validation provenance.
