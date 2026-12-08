# Known-zero inverse and shared scale products are stronger baselines

An executed F2 inverse now omits terms known to be zero from source/weight-code
support. For all 48 frozen operators, both axes and all seven controls, its
sequential-scale outputs match the previous dense inverse byte for byte. It
reduces inverse additions by 24.37%. This benefits every control and is not a
new advantage attributed to dynamic scale sharing.

A second executed variant forms the shared activation/weight scale once and
reuses it for the two vertical inverse outputs. It reduces multiplications
further, with small additional arithmetic discrepancy on these inputs. It also
changes some BF16 stores. Both optimizations are established algebraic controls,
not a newly claimed convolution or quantization algorithm.

## Matched execution and arithmetic limits

Each quantization control evaluates its existing symmetric-INT8 code products
once, using the exact FP32 SGEMM numerical oracle. This is not execution of
native INT8 instructions or the target accelerator. The 221,824 issue vectors
are counts under the declared K256/N128 contract. The same returned vectors feed three collectors: the old dense inverse,
the support-aware sequential inverse, and support-aware combined scaling.
No extra matrix multiplication chooses or validates these inverse alternatives.
Every old code grid, baseline output, metric and work field replays exactly.

The inverse consumes contributions in the original K/column/coordinate/window
order. Structural flags come from code-zero rows and prepared weight banks;
observed cancellation is never used to omit a term. Each output role retains
its original nonzero term order. First assignment, leading negation and zero
synthesis are counted separately from additions.

The checked sequential identity requires finite FP32 arithmetic, native integer
products with positive zero, and no scaling underflow to zero. A leading
negative term explicitly canonicalizes zero to match subtraction from positive
zero. Synthetic tests cover every four-coordinate presence pattern, multiple
K groups, actual zero products and invalid support. The implementation rejects
inputs outside this stated proof domain; this is not a universal IEEE rewrite
or a claim about arbitrary device arithmetic.

Let p0..p3 be the four coordinate products in one inverse column. The vertical
outputs are p0+p1+p2 and p1−p2−p3. When ON shares both source and prepared-weight
steps across these coordinates, the ordinary sequential scaling is `(v*a)*b`
for each live output v. The combined variant instead computes `s=a*b` once,
then `v*s` twice. Two live outputs therefore cost three rather than four
vector multiplications. One live output retains the original two operations.
This changes FP32 association; equivalence over real arithmetic is insufficient.

Only one additional output-width scale vector is retained: at N128 it occupies
512B. The six main FP32 planes remain. Invalid combined scales return to the
sequential path, counting the failed formation as extra work. No such fallback
occurs in the frozen campaigns; adversarial overflow/zero-scale tests verify it.
Support metadata, copies, sign/zero handling, exception selection and physical
ports remain paid. The reference does not establish a bounded physical allocator
or a scheduled hardware pipeline.

## Numerical evidence

Each policy covers 4,521,984 output words across 48 old SANA decoder operators
and two existing captured inputs. These are local operator interventions, not a
complete changed network or final-image quality test. The additional norm below
compares combined scaling with its matched sequential dense inverse.

| Policy | Original-reference relative L2, column | Original-reference relative L2, row | Additional arithmetic relative L2, column / row | Changed BF16 words, column / row |
|---|---:|---:|---|---|
| Current guard R=1.5 |0.01927125|0.01895493|5.73e−9 / 4.80e−9|44 /27|
| Current guard R=2 |0.01927745|0.01895891|8.93e−9 / 7.02e−9|90 /70|
| Current guard R=4 |0.01931346|0.01898488|1.31e−8 / 1.15e−8|175 /168|
| Always ON |0.02372726|0.02258735|5.34e−8 / 5.37e−8|225 /232|

At R2, combined scaling changes 806,460 FP32 words for the column variant and
717,058 for the row variant despite the small norm. The sequential supported
variant changes zero FP32 or BF16 words in every control. Coarse prepared-weight
scales remain the dominant additional error relative to independent-coordinate
weights; these changes do not remove that quality tradeoff.

An independent accounting implementation checks 1,344 operator/variant records
against separately generated per-operator support plans. It also re-aggregates
regional errors and rejects corrupted counts or hidden exception fallback.
It does not reconstruct numerical tensors from summary statistics alone.

## Stronger service comparisons

All variants retain 221,824 modeled array-issue vectors and the same fixed FP32 return
traffic. The pruned inverse uses 339,200 vector additions rather than 448,512.
The equally pruned OFF baseline requires 443,648 scale-vector multiplications.

| Policy | Column scale multiplications | Row scale multiplications | Column shared-ALU additions + multiplications | Row shared-ALU additions + multiplications |
|---|---:|---:|---:|---:|
| OFF |443,648|443,648|782,848|782,848|
| R=2, combined scales |315,210|332,022|654,410|671,222|
| R=4, combined scales |234,207|246,057|573,407|585,257|
| Always ON, combined scales |183,936|183,936|523,136|523,136|

These are full-width vector actions for the stated graph. Relative to the
same pruned OFF baseline, R2/R4 reduce shared-ALU addition/multiply actions by
16.41/26.75% for column mode and 14.26/25.24% for row mode. Copies/sign handling
are reported separately; alternative service calculations charge them either
zero or one shared-ALU action. The zero-cost case is not a hardware claim.

Separate source/weight multiplication pipelines can still hide ALL scaling
reductions. With one addition vector/tick, the common addition demand 339,200
dominates every mode; with two, every mode reaches the array floor 221,824 in
the declared ideal-overlap model. The combined variant assigns scale formation
to the source-multiply pipeline and retired products to the other pipeline.
Dependencies, finite queues, range/quantizer/frontend work and memory service
are omitted. These are necessary demand bounds, not achieved cycles, speedup
or energy. Scalar operation count versus MAC count alone cannot decide value.

The scale-reuse cost model could admit a two-input/two-output support pattern
that the old scaled-vector-count guard rejects. A source-header-only screen
checks that alternative at all three thresholds: it admits ZERO additional
groups here. Its synthetic opportunity is retained, but no new numerical
controller or quality result is claimed from those unchanged decisions.

## Interpretation and next gate

Known-zero pruning and scale-product reuse are strong controls that an adaptive
policy must beat fairly. They are supported by actual numerical execution here;
no new neural inputs or weights were downloaded. Axis sharing still needs a
credible target resource configuration and complete-network quality. If only a
weak shared postprocessor benefits, retain this as a component and broaden the
search to source/result traffic and array work rather than more thresholds.

The distinction from prepared Winograd scale-factorization methods remains
important: [Chen2023 FSQ](https://papers.nips.cc/paper_files/paper/2023/hash/400a2e6a82520b690810b97fd67fcc4e-Abstract-Conference.html)
fits output-scale factors, while [Pan2025](https://arxiv.org/abs/2412.19867)
uses live group quantization and prepared transform scales. Neither generic
scale movement nor removal of known zeros is claimed as new here. A focused
refresh of the existing reviews found no new paper requiring a duplicate entry.

## Reproduction

[Six preserved payloads](statistics/2026-12-08-supported-inverse/README.md)
include both actual receiver campaigns, both support-plan versions, the independent
audit and host resources. They retain all per-operator results without saving
model, activation or output tensor arrays. Historical source blobs match their
recorded hashes. The 559-test regression and Ruff checks pass.

The source-only plan reads the previous compressed source headers directly.
For numerical replay, provide the original frozen raw/work reports and cached
weights; no download or capture is performed:

```sh
python scripts/probe_supported_axis_receiver.py --raw results/raw-winograd-frontends-20261206/report.json --previous reports/statistics/2026-12-08-axis-scale-sharing/results/axis-sharing-column-verified-20261208/report.json.gz --axis column --output results/new-supported-column
python scripts/probe_supported_axis_receiver.py --raw results/raw-winograd-frontends-20261206/report.json --previous reports/statistics/2026-12-08-axis-scale-sharing/results/axis-sharing-row-receiver-20261208/report.json.gz --axis row --output results/new-supported-row
```

Run under the bounded memory/no-swap/disk guard. Maximum charged campaign memory
is about 2.03GB, with no OOM. Host duration is validation cost, never chip time.
