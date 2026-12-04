# Early spatial representation across a global normalization barrier

A spatially compressed detail-row mask can survive GRN when the original current
norm statistics and the transformed bias are handled explicitly. The local
arithmetic mechanism passes independent replay. Its compression/error tradeoff
is not yet a quality-matched full-model or physical-energy result.

## Operator identity and scope

Let X be the M-by-C activation, U an orthogonal map on its spatial rows and
V=UX. GRN's original per-channel spatial norms g are unchanged by this exact
real-arithmetic basis change. With native gamma/beta parameters and normalized
current norms n, its channel gain is a=1+gamma*n. The corresponding transformed
output is V*diag(a)+(U*1)*beta^T. For a complete4x4 Haar block, U*1 is4 at the LL
coordinate and zero at its details; identity-mapped real edges retain1.

Thus an omitted detail row remains zero after the affine stage, including its
bias. A receiving pointwise product can keep it absent; its own bias must be
handled in the original domain after the inverse, or transported separately.
The result requires original statistics gathered before destructive compression.
Recomputing them from lossy coefficients changes the operator.

This scope covers GRN immediately followed by a channel-linear operator. A
spatial basis does not generally commute with per-token RMSNorm/LayerNorm over
channels or with GELU/SiLU. In particular, GN->SiLU->Conv in a decoder is not
covered by the affine argument. Generic normalization/basis invariance is an
established principle, including
[QuaRot](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf).
The present observation alone does not establish a new algorithm.

## Native capture and independent local checks

One already-used native224 image supplies all18 ConvNeXtV2 Tiny GRNs. Original
input/parameter/norm values are retained. Hooked/unhooked/native-parent logits
and one matching receiver source are byte-identical. Each local control starts
from this native trajectory; the controls do not form a modified whole network.

Without compression, maximum per-operator relative L2 against the transformed
native GRN result is1.264e-7 for ordered FP32 transport,1.394e-7 for a collapsed
affine expression and5.300e-7 when recomputing norms in the uncompressed basis.
FP64 affine/norm checks are1.323e-16/1.645e-15. These are observed local errors,
not universal bit identities. Applying ordinary bias at every basis coordinate
is a wrong control and reaches relative error1.462 on these operators.

The independent auditor checks all144 local output identities and per-row/
per-channel errors, checkpoint parameters, format sizes and1638 current source
certificates freshly rebuilt from the captured values. It imports no producer
selector/basis/probe. Its separate Haar steps are tested against a literal matrix;
clipped code moments include positive/negative extremes and K257 tails.

## Local storage and post-normalization errors

Original current-input GRN statistics are preserved for every compressed case.
Fixed integer controls use live binary steps per row/K256 group. Joint t4/t6
uses the existing0/4/6/8 controller on PRE-GRN Haar coefficients, protecting LL8.
Their certificates concern that pre-GRN fine8 representation. They are not
post-GRN or end-to-end accuracy guarantees.

The table concatenates local GRN output errors over the18 native invocations.
This pooled local norm is not network-output error or a population metric.
Sum source B describes encoded volume across those invocations, not peak memory;
maximum source B is the largest single retained source, before scratch/ports.
Potential omitted MACs use actual receiving weight shapes, not measured hardware
work or energy. BF16 values occupy2B each; integer storage includes format metadata.

|Early source|Sum source B|Maximum source B|Pooled local post-GRN relative L2|Omitted rows|Potential receiving MACs omitted|
|---|---:|---:|---:|---:|---:|
|raw_bf16|17160192|2408448|0.001907|0|0.000%|
|raw5|5444544|765184|0.244845|0|0.000%|
|raw6|6515904|915712|0.123115|0|0.000%|
|raw8|8660928|1216768|0.030501|0|0.000%|
|basis_bf16|17160192|2408448|0.001938|0|0.000%|
|basis8|8660928|1216768|0.029223|0|0.000%|
|basis-joint-t4|4714240|628032|0.275371|1809|12.654%|
|basis-joint-t6|5861184|796096|0.146016|79|0.756%|

All1809 t4 and79 t6 omitted detail rows remain zero after the transported GRN,
out of13671 source rows. Their downstream pointwise projections contain
2080899072 mathematical MACs on these shapes. This is a local potential count;
no receiving product or modified classifier was executed in this experiment.

T4 uses13.41% fewer source bytes than raw5, but its pooled local error is larger
(0.27537 versus0.24485). T6 uses10.05% fewer bytes than raw6 but also has larger
local error (0.14602 versus0.12311), with only0.756% potential receiving MAC
removal. Neither is a quality-matched dominance claim. Basis8 slightly lowers
local error at unchanged source size and no row removal; the transform remains
additional work. Basis BF16 alone does not improve the raw BF16 local frontier.

## Dataflow implication and next gate

A possible implementation retains compressed V across the global-statistics
barrier, then applies channel gains and LL-only bias on retained rows. Reusing
that mask could avoid a second post-GRN all-K observer/fine8 retention stage.
It does not remove the earlier encoding, transform, norm acquisition, global
barrier, decoder or final inverse. A producer may need line buffers or a different
output order; the present CPU probe establishes none of those schedules.

Channel-dependent gains prevent treating the pre-GRN row/K256 exponent as the
unchanged integer matrix-input scale. A defined post-gain representation, such
as current A8 group requantization, remains necessary. The final inverse precedes
the receiving bias. No extra matrix product is needed to choose the early modes.
Fixed direct5/6 pre-GRN storage and a simple post-GRN encoder are strong controls;
a BF16-only capacity comparison would be insufficient.

A complete paired numerical test must therefore modify both the normalization
representation and its receiving operator, use the same weight/arithmetic
baseline, and check final outputs. Pre-GRN source certificates cannot replace
that task check. The stricter local variant is already a weak matrix-pruning
point; the aggressive tradeoff is the more informative initial integration test.
This is a candidate composition for further evaluation, not a selected novel
contribution or target energy result.

[All captured data/statistics and reproduction instructions](statistics/2026-12-04-spatial-grn-transport/README.md)
are retained. Capture/probe source is402f36d32617b04c5ba57fc75b487d6400006ebb;
independent audit isfaeb15d6446107f74e99da338cfe7114e5980539.45 primitive/budget/
framework cases and20 independent replay/framework/certificate cases pass
(the suites overlap). Jobs were bounded offline CPU with zero swap; actual
process RSS904700/921220/900832KiB. No GPU, model/data download or target timing
measurement was used.
