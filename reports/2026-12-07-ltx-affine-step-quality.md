# Complete-step affine precision and branch-coordinate controls

The [native reentry gate](statistics/2026-12-07-ltx-native-step-reentry/README.md)
now supports actual projection interventions on one complete LTX step. The
[affine evidence](statistics/2026-12-07-ltx-affine-step-quality/README.md) and
[fixed-transform evidence](statistics/2026-12-07-ltx-d4d-step-quality/README.md)
preserve every measured variant, including unfavorable outcomes. No new model
or persistent activation/output arrays are created.

## Matched model-level setup

Use the existing pinned LTX0.9.7 short clip:9 frames,256×256,CFG3.0,step21,
starting from its saved after-step20 latent. Each campaign first reproduces
the original complete native step bytes. Then change self-attention output
and FFN last projections in all48 blocks,96 projections per variant. Other
operations remain native BF16. Each variant starts from the same old latent
and gets a fresh scheduler at the original index. Both campaigns have identical
native transformer/guided/latent identities and96 weight-grid hashes.

W8 uses per-K256/output-column containing FP32 range scales. A8/A9 use current
row/K256 zero-containing ranges, also with general FP32 scales. These are not
POT grids or offline-fitted activation scales. Required integer products merge
before source scaling, then weight scaling, ordered FP32 K accumulation, one
bias addition and native BF16 projection store. Source preparation is host
reference work; its cost is not an implemented hardware observer cost.

The unquantized-source W8 control uses explicit grouped FP32 products, so its
difference from native combines weight quantization with changed accumulation
arithmetic. It is a useful control, not a mathematical error floor: added
activation error can interact with existing errors rather than simply add norms.

The fixed [Diff4Diff](https://arxiv.org/html/2611.36272v1) control quantizes mean
and full branch difference, then reconstructs the original coordinates before
bias/nonlinear processing. This established method is adapted to these grids;
the paper's host quantizers and reported benchmarks are not reproduced here.
The unquantized-source transformed control also exposes finite-precision changes
from the coordinate conversion and reconstruction.

## Actual one-step error

Relative L2 percentages against the same native reference are:

| Projection path | Full two-branch prediction | Guided prediction | Actual Euler update | Resulting latent |
| --- | ---: | ---: | ---: | ---: |
| Unquantized-source W8 | 0.8184% | 2.9278% | 2.9278% | 0.09925% |
| A8/W8 | 1.0704% | 3.6586% | 3.6586% | 0.12403% |
| A9/W8 | 0.8769% | 3.0937% | 3.0937% | 0.10488% |
| Mean–delta, unquantized-source W8 | 0.8355% | 2.9433% | 2.9433% | 0.09978% |
| Mean–delta A8/W8 | 1.2733% | 4.4675% | 4.4675% | 0.15145% |
| Mean–delta A9/W8 | 0.8714% | 3.0397% | 3.0397% | 0.10305% |

The small latent error conceals a larger prediction/update change. Guidance
combines two prediction errors, and the Euler step scales the prediction before
adding it to the old latent. Neither per-branch relative error nor relative
latent error alone establishes preservation of the guided update. Both branch
metrics, guidance metrics and update metrics are retained explicitly.

At these settings, A9 lowers guided relative error15.44% versus A8 at unchanged
W8. The fixed mean–delta transform instead worsens the A8 result22.11%, while
improving A9 by1.74%. Coding basis and precision therefore cannot be assumed
to give independent gains in this example. This does not refute the published
method: the model, quantizer, modified sites and one-step protocol differ.

No numerical acceptance budget was imposed. These results establish measurable
changes, not acceptable decoded-video quality. A full quantized trajectory,
multiple prompts/steps and actual task/fidelity metrics remain outside this run.

## HIGH-reference opportunity in the expanded execution

Independent-branch A9 evaluates983,040 source rows across all96 modified
projections. Their source-only exact-HIGH plans have945,177 seeds and37,863
repeat rows,3.85% repeats. Mean–delta A9 has953,660 seeds,27,332 repeats and
2,048 zero-HIGH rows across the same row count, in its transformed coordinates.
These are per-K256/M128 plans, before N-panel replay; the functional GPU run
still executes dense required LOW/HIGH products and does not implement reuse.

The earlier three-block/two-step native sample had24.42% HIGH repeats. The new
full-depth result shows why that sample cannot supply a model-wide reuse rate.
Depth, timestep and modified intermediate state all changed, so their individual
causal contributions are not identified. Input statistics here come from each
variant's own modified trajectory, not matched source tensors across variants.
Source-coordinate error sums likewise cannot be compared across coding bases
without reconstructing their branch-space meaning.

The [FIFO-free scheduling study](2026-12-07-tagged-high-stream.md) already showed
how source/RESULT constraints can erase packet-count speedups. The smaller
expanded-trace repeat rate is another limit on a standalone reuse claim.
No physical energy reduction follows from these counts.

## Execution and validation limits

The CUDA primitive matches independent integer/scaled references on all twelve
existing receiver panels; A9 also matches previous final FP32 identities.
The strengthened A8 gate independently checks final ordered FP32 accumulation
and bias. These gates use firstN128; complete-step interventions execute all
output columns in N128 panels using the same backend.

The combined suite passes224 tests. Each campaign streams one block at a time
inside3GiB/no swap and a live4GiB Windows-host disk guard. The two complete
campaigns each load103.42GB of existing parameter data across four passes;
this is I/O volume, not added disk usage. No new model is downloaded and no
activation/output tensor archive is saved. The cgroup reaches its cap through
page-cache reclaim, with no OOM/kills.

CPU quantization, CUDA execution time and scalar operation counts are not target
throughput or energy. Producer pairing, transformed-input storage, quantization
hardware, pipeline registers, output inversion and RESULT ports remain explicit
implementation costs. The fixed transform introduces no extra matrix product,
but cheap scalar arithmetic can still consume finite vector-unit service.
