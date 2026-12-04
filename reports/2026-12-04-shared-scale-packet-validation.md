# Shared-scale precision cells: full-model and disjoint-holdout controls

This follows the [GRN precision-family study](2026-12-04-grn-precision-families.md).
One128-value range packet retains one FP32 fine8 scale. Four32-value cells can
choose4/6/8-bit shift queries; four two-bit modes occupy one byte. A pooled
integer-error budget uses a fixed four-stage/nine-state dynamic program.
Independent cell budgets provide a simpler control with the same scale/header.
Both are instances of established precision allocation, not algorithm-priority
claims. Receiving matrix operands remain A8, with fixed INT8 weight queries;
all actual numerical execution uses reconstructed FP32 tensors and Torch kernels.

## Fixed100-image development group

Each policy executes the complete cached ConvNeXtV2Tiny model on the same100
images as the earlier study. Thresholds1/8 and1/16 were declared before results.
Source MB includes all18 pre-GRN code/scale/tag/plane-index layouts per image;
it is not peak memory or transferred bytes. Logit L2 is against native FP32.

| Source policy | Correct/100 | Original agreement/100 | Source MB/image | Relative logit L2 |
|---|---:|---:|---:|---:|
| uniform6 | 81 | 100 | 6.703200 | 0.140164 |
| direct6 | 79 | 98 | 6.703200 | 0.074104 |
| shift468-t3 | 80 | 99 | 6.723270 | 0.107138 |
| shift468-t4 | 80 | 99 | 7.395257 | 0.057148 |
| cell468-t3 | 79 | 98 | 6.872286 | 0.094048 |
| cell468-t4 | 80 | 99 | 7.625023 | 0.061920 |
| fine8 | 81 | 100 | 8.848224 | 0.026312 |
| packet468-t3 | 80 | 97 | 6.163026 | 0.199203 |
| packet468-t4 | 81 | 100 | 6.978036 | 0.081178 |

At1/16, pooled cells preserve100 original predictions with5.64% fewer counted
source bytes than whole-packet shift selection, or8.49% fewer than independent
cell selection. Their larger logit error shows that a smaller error norm does
not universally order predictions. Fixed remapped6bits remains smaller still.
At1/8, pooled allocation saves more bytes while changing three predictions.
These are end-to-end policy comparisons on different intermediate trajectories,
not per-layer error comparisons on identical source tensors.

## Disjoint200-image holdout

This second group uses20 images per class, offset by ten after the eight-image
diagnostic reservation. The three policies below were declared before this
run; no threshold was fitted to heldout labels. Path, raw-file and processed-image
hashes are disjoint from the development manifest. The independent audit binds
the parent report and verifies all three kinds of disjointness and uniqueness.

| Source policy | Correct/200 | Original agreement/200 | Source MB/image | Relative logit L2 |
|---|---:|---:|---:|---:|
| fine8 | 161 | 199 | 8.848224 | 0.028004 |
| uniform6 | 161 | 192 | 6.703200 | 0.144880 |
| packet468-t4 | 161 | 193 | 6.977018 | 0.085001 |

The native model has160 correct answers. Weights-only and fine-source queries
have161; this is a finite-sample observation, not an accuracy-improvement claim.
Against the fine-source control, uniform6 changes seven predictions and pooled
1/16 changes six. Each fixes two previously wrong answers and loses two correct
answers. Their sole mutual prediction difference is on a sample both classify
incorrectly. Thus this holdout shows no Top1 advantage for the more complex
pooled controller. It trades about4.1% more source payload for smaller logit
error; the task value of that tradeoff is unproved. Keep this holdout separate
from the development group rather than retrospectively calling300 images heldout.

## Full denominators and remaining costs

There is no compute-precision change here. Expanded FP32 sources total
34.320384MB/image. Counting two source-retention edges alone gives21.15% savings
for heldout pooled1/16, versus24.24% for uniform6, against fine8 storage.
Adding two unchanged FP32 edges lowers these conditional byte savings to4.33%
and4.97%; adding four lowers them to2.41% and2.77%. These are explicit scenarios,
not measured mandatory edges, a bank schedule or target energy. Weights, other
operations, alignment, observer/DP/decoder work and simultaneous lifetimes can
reduce the system benefit further. Streaming/bypass changes require a new ledger.

The controller evaluates three scalar code functions and reductions, with four
cell partials. It has48 valid DP state/action transitions per packet; independent
cell gates have less control work. These are counts, not cycles. Software traces
retain all twelve uint32 statistics per packet. The164-bit mathematical field
count is not a deployed packed observer or free state. Only mode/scale/code
bytes are counted in the proposed source payload; target transient state and
its ports/power must be implemented and charged separately.

## Integrity, resources and reproduction

All eight new full-model campaigns and independent audits pass. The pooled
auditor enumerates all81 allocations for every recorded packet without importing
Torch or the selector. Saved raw rows on the first input in each layer independently
check actual statistics and reconstruction. Unsampled raw-statistic construction,
spatial norms and model execution remain inherited. Changing mode bytes,
statistics, source samples or scale-count conventions is rejected even after
refreshing array hashes. The unit suite contains79 passing affected tests.

Bounded NPZ chunks retain every recorded array with per-file hashes and strict
unique-key checks. The unsharded/sharded original, weights-only and fine-source
control logits are byte-identical. Additional repeated native/weights controls
are byte-identical across policies. The largest new NPZ is23.15MiB; peak model
RSS is1064–1097MiB on development runs and1192–1231MiB on heldout runs.
All runs used two CPU threads, offline cached inputs,1800MiB memory limits and
zero permitted swap. No checkpoint download, heavy GPU job or full checkout copy
was needed. Chunking is evidence storage, not a hardware tiling implementation.

Complete development evidence is in
[shared-scale packets](statistics/2026-12-04-shared-scale-packets);
complete heldout and paired-frontier evidence is in
[packet holdout](statistics/2026-12-04-packet-heldout).
Cross-study comparisons require the earlier
`2026-12-04-grn-precision-families` and `2026-12-04-grn-retention` capsules.
The immutable source branch `snapshot/packet-holdout-v1-2026-12-04` points to
`4242b4a459b2164ee7a56af7818fe53574c235f1`, preserving actual producers
`7706386d` and `fa017810` and all their dependencies. Exact checkpoint/image
identities, source hashes and pinned environment versions remain in reports.
No additional dependency is required beyond the existing pinned environment.

A heldout policy can be regenerated with cached inputs and the restored parent
manifest in a fresh output directory:

```sh
.venv/bin/python scripts/probe_cpu_code_budget_vision.py --weights-int8 \
    --per-class 20 --sample-offset-per-class 10 --cases fine8 \
    --grn-storage recomputed --grn-storage-group 128 \
    --grn-storage-policy packet468-t4 --array-shard-images 10 \
    --disjoint-from results/cpu-grn-storage-g128-recomputed-100-20261204 \
    --output results/reproduced-heldout-packet
.venv/bin/python scripts/audit_cpu_code_budget_vision.py \
    --evidence results/reproduced-heldout-packet \
    --geometry results/cpu-codebudget-convnextv2-geometry-20261204.json \
    --output results/reproduced-heldout-packet-audit
```

`summarize_source_policy_frontiers.py` reads complete bound comparisons and emits
paired prediction transitions, logit errors and conditional traffic denominators.
It preserves corrected answers, lost answers and changed-but-still-wrong cases
separately. A source-size or error-norm result alone is not final task quality,
physical energy or evidence of a novel useful controller.
