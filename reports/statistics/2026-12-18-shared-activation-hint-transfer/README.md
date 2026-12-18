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
