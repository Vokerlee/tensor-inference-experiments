# Runtime source precision at a global-normalization storage boundary

Eleven new whole-model policies use the same100 fixed Imagenette validation
images and cached ConvNeXtV2Tiny checkpoint as the earlier GRN study. Weights
are fixed per-channel/per-K256 INT8 queries. Receiving MLP operands remain A8;
only pre-GRN source storage changes. Producer groups contain128 values;
GRN statistics are recomputed from reconstructed storage. Execution uses
FP32 reconstructed tensors and ordinary CPU Torch kernels, not packed target
instructions. No activation calibration or label-based threshold search occurs.

The parent fine8 control retains81 correct predictions and all100 original
predictions. Twenty-two repeated original/weights-only comparisons are byte
identical. Every new campaign passes the independent logits/labels/weights/
selection/state/geometry audit. All family decisions are checked from captured
integer summaries; four raw rows per layer on the first input are independently
reconstructed. Unsampled source-statistic construction and model execution
remain inherited. Complete summaries, masks, norm states and logits are retained.

## Matched full-network outcomes

`direct` quantizes the current source directly. `uniform` maps fine8 codes to
a separately scaled lower-bit grid. `shift` uses a power-of-two change from
the fine8 scale with signed saturation. Adaptive tolerances t2/t3/t4 denote
relative source increments1/4,1/8,1/16; they were declared before results.
Source MB includes codes/scales, and tags/plane offsets when selected dynamically.
It is the sum across all18 GRN sources per image, not peak residency or traffic.
Relative logit L2 uses float64 arithmetic against the native FP32 model.

| Storage policy | Correct/100 | Original prediction agreement/100 | Source MB/image | Relative logit L2 |
|---|---:|---:|---:|---:|
| fine8 | 81 | 100 | 8.848224 | 0.026312 |
| direct4 | 73 | 83 | 4.558176 | 0.720743 |
| direct6 | 79 | 98 | 6.703200 | 0.074104 |
| linear468-t2 | 79 | 92 | 5.485269 | 0.434243 |
| linear468-t3 | 79 | 98 | 6.733657 | 0.142472 |
| linear468-t4 | 80 | 99 | 7.273695 | 0.072701 |
| shift468-t2 | 80 | 91 | 5.236255 | 0.434739 |
| shift468-t3 | 80 | 99 | 6.723270 | 0.107138 |
| shift468-t4 | 80 | 99 | 7.395257 | 0.057148 |
| uniform-shift6 | 80 | 99 | 6.703200 | 0.105104 |
| uniform4 | 72 | 85 | 4.558176 | 0.763103 |
| uniform6 | 81 | 100 | 6.703200 | 0.140164 |

Uniform6 preserves all original predictions here, with24.242% fewer counted
source bytes than fine8. The t3 families select almost entirely6bits and carry
extra tags, while changing predictions. Tighter policies trade more8bit storage
for smaller logit changes. Direct6 has smaller logit L2 than remapped uniform6
but changes two predictions. Neither local source error nor aggregate logit L2
orders classification outcomes universally. This100-image subset does not
establish full-ImageNet equivalence or statistically significant accuracy gains.
Fixed6 requires no adaptive integer observer, a material cost advantage.

## Stronger storage baselines and finite capacity

On the two earlier BF16 trajectories, lossless exponent32 streams can omit
per-cell offsets under sequential access. All finite signed BF16 patterns
roundtrip through the generic stream; explicit escape mixtures, malformed
streams and an expansion example are tested. The first GRN source requires
1,893,676–1,935,148 bytes including a16-byte producerN128 plane-index count.
It fits an illustrative2MiB budget with96KiB reserved on all100 observations.
Thus INT8 does not uniquely enable that capacity crossing. A real bank schedule,
workspace requirement, codec throughput and energy remain unproved.

Lossless fine8 signed-width32 and base-delta32 controls count their complete
sequential headers and scales. Typical base-delta counts are about8.25MB/image
on these trajectories. These are size controls, not deployed encoders. Original
source trajectories differ across policies; do not treat their local errors as
paired measurements on identical intermediate values.

## Shared-scale cell allocation pilot

A separate saved-source pilot uses828 identical128-value packets: four raw rows
from each of18 first-input layer contexts in the original fine8 retention run.
Each packet shares one scale across four32-value cells. Two bits per cell give
one mode byte for4/6/8-bit choices; scales and tags cost5bytes/packet. A classic
nine-state dynamic program minimizes payload under the pooled integer budget.
There are48 valid state/action transitions; reduction/lookup/pipeline/bank cost
is not measured. The counted per-cell observer fields total164bits/packet,
which are transient in the proposed count, not free persistent metadata.

At tolerance1/8, the pooled count is75,628B versus81,772B for the whole-packet
selector with the same header:7.514% smaller. Fixed6 counts82,800B; fine8 counts
109,296B without mode tags. The additional pooled saving is7.372% at1/4,
8.178% at1/16,0.642% at1/64 and zero at1/256. At very strict tolerances the
mode byte can make either variable format larger than untagged fine8.
An independent auditor reconstructs parent fine codes and enumerates all
828×7×81 candidate allocations, verifying optimal costs, integer errors and
mode tie breaking. This does not establish full-network quality or hardware gain.
Code-domain energy sums across groups with different real scales are diagnostics,
not aggregate real-source or final-network errors.

## Evidence and reproduction

The [complete capsule](statistics/2026-12-04-grn-precision-families) retains29
JSON reports and46 attachment references with content deduplication. No model
checkpoint is included; the largest unique NPZ is below100MiB. Files retain
full recorded scientific values. Sources are preserved in immutable branch
`snapshot/precision-family-and-packet-v1-2026-12-04` at
`9f342d70f3b41a47433902c54906a4a2c998a689`. Original and direct campaigns record
9d120375 and9f342d70 respectively; pilot/audit commits are recorded separately.

Cross-campaign comparisons also require the parent capsules
`2026-12-04-grn-retention`, `2026-12-04-code-budget-fixed-weights` and
`2026-12-04-code-budget-vision`. Checkpoints and source images remain regenerable
pinned inputs, outside these capsules. Requirements inherit the existing pinned
modern-model environment; no additional package is needed.

Verify the committed bytes without relying on ignored local files:

```sh
.venv/bin/python scripts/verify_evidence_git.py --repository . --revision HEAD \
    --prefix reports/statistics/2026-12-04-grn-precision-families
```

To regenerate a policy in a fresh output directory with cached inputs:

```sh
.venv/bin/python scripts/probe_cpu_code_budget_vision.py --weights-int8 \
    --per-class 10 --cases fine8 --grn-storage recomputed \
    --grn-storage-group 128 --grn-storage-policy shift468-t3 \
    --output results/reproduced-source-policy
.venv/bin/python scripts/audit_cpu_code_budget_vision.py \
    --evidence results/reproduced-source-policy \
    --geometry results/cpu-codebudget-convnextv2-geometry-20261204.json \
    --output results/reproduced-source-policy-audit
```

Use the recorded policy names and the two-thread/offline configuration. Reports
preserve exact source hashes, checkpoint/image manifests and numerical settings.
The archived comparisons and capacity sweeps record their exact parent hashes.
No CPU time, logical byte count or local-error certificate is presented as target
latency, energy or full-network quality certification.
