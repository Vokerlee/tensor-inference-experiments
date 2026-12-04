# Local spatial precision, row elision and inverse placement

## Finding and scope

A current-input integer controller can remove whole spatial-basis rows while
retaining useful classification quality in this bounded experiment. Across100
new ConvNeXtV2 Tiny inputs, its `energy-t4` variant removes8.48% of whole-model
matrix/convolution mathematical MACs and stores about7.62% fewer code-plus-
metadata bytes than dense POT6. It has80 correct answers versus81 for POT6;
there is no established accuracy or hardware-energy advantage.

Inverse placement is consequential. Under an explicit SRAM-mediated partial-
sum baseline, fusing the inverse before dense final storage reduces counted
result traffic by15.31%; materializing and rereading transformed results
increases it by9.25%. A PE-local K-retention baseline has no corresponding
result-SRAM saving. These alternatives need a realizable schedule before any
target energy or speed conclusion.

All18 MLP output projections are modified; they cover46.7037% of the model's
4,455,531,264 mathematical matrix/convolution MACs per224px image. Other graph
operations remain native FP32. Inputs are100 fixed cached Imagenette160
validation images, ten/class at offset30, preprocessed to224px with the pinned
1000-class checkpoint. They are disjoint from the20-image mechanism pilots,
but not a new held-out selection after examining every variant below.

## Mechanism and arithmetic contract

For a complete local spatial block X, orthogonal Haar transform H and a fixed
channel-linear weight matrix W, XW = H^T((HX)W). The transform changes the M
axis, leaving channel weights unchanged. Bias is applied after the inverse.
The implementation uses4x4 interior blocks and direct8 for real incomplete
boundary rows. It never counts padded spatial zeros as saved receiver work.

Current coefficient ranges define fine8 POT codes per row/K256 group. Three
integer-square streams observe the fine norm and errors of remapping those
codes to signed4/6. Directed right-shift alignment lower-bounds the norm and
upper-bounds candidate errors in one current-tile squared unit. The controller
first attempts whole-row pruning, then4/6/8 for retained rows, in fixed
finest-first order. The LL row remains8. At tolerance t it accepts only while
total upper squared error <= lower fine8 squared norm / 2^t. No global sorting,
extra receiver product, output prediction, label, calibration or trained
activation threshold selects modes.

Parseval bounds the real-linear inverse source change relative to the fine8
coefficient representation. It does not include fine8 quantization error from
the original source, floating inverse rounding or nonlinear network propagation.
Normal FP32 source steps are the current supported domain. The identity
control uses the same integer budget on original spatial rows, without a
transform, inverse or protected LL row.

Only retained rows enter `torch.nn.functional.linear`; zeros are scattered
before the inverse. Products use reconstructed FP32 source/weight values and
Torch accumulation. Prepared W8 weights have per-output-channel K256 linear
scales; these weights are identical across the quantized cases. This is a
full-model quality oracle, not native INT32 grouped execution, an INT4/INT6
matrix kernel or a packed hardware implementation.

## Matched100-input results

“Agreement” counts predictions equal to the original native model, independently
of correctness. Relative L2 compares logits to native logits. Code bytes exclude
scales/modes. MB below means decimal10^6 bytes, summed over all100 inputs.

| Case | Correct /100 | Native agreement /100 | Logit relative L2 | Whole-model MACs removed | Code MB |
|---|---:|---:|---:|---:|---:|
| Native FP32 |79|100|0|0%|—|
| W8 only |80|99|0.0121|0%|3432.04 (FP32 source)|
| Direct linear8 |80|99|0.0205|0%|858.01|
| Direct POT8 |80|99|0.0284|0%|858.01|
| Direct linear6 |80|98|0.0794|0%|643.51|
| Direct POT6 |81|96|0.1279|0%|643.51|
| Direct linear4 |77|91|0.4531|0%|429.00|
| Direct POT4 |70|84|0.7366|0%|429.00|
| Haar fine8 POT |80|99|0.0331|0%|858.01|
| Haar fixed LL8/detail4 linear |80|97|0.1238|0%|503.77|
| Haar energy-t8 |81|98|0.0452|0.890%|762.89|
| Haar energy-t6 |81|97|0.0857|3.152%|686.06|
| Haar energy-t4 |80|94|0.2224|8.478%|595.19|
| Identity energy-t6 |80|98|0.1183|0.344%|754.17|
| Identity energy-t4 |78|92|0.2616|3.704%|703.52|

Haar t4 removes18.15% of MACs in the selected projections. Identity t4 is worse
on the measured code/work/quality axes, but has no transform cost; this is not
hardware dominance. Fixed LL8/detail4 stores less than the adaptive policy and
has better native agreement, while retaining every receiver row. POT6 is a
stronger accuracy control than the initial linear6 comparison. The adaptive
policies form a tradeoff, not a universal improvement. Differences of one or
two correct answers on this subset do not establish population quality.

The20-image pilots are retained in full. An earlier maximum-residual L-infinity
gate preserved all20 native predictions at `auto-t4` but removed only0.138%
whole-model MACs, with128.56MB source codes versus128.70MB for dense linear6.
Its more permissive settings changed predictions or lost a correct answer.
This variant is weak after overhead. The later Frobenius controller also uses
asymmetric4/6 signed clipping instead of that variant's symmetric clipping;
their comparison is not solely an ablation of error metric.

## Conditional storage and result-path costs

Arbitrary linear source scales are FP32,4B/group; POT source exponents are
int16,2B/group. Adaptive row modes require2bits per interior coefficient row.
The historical hypothetical2B scale counter is not used for linear controls.

| Case | Codes + compatible scales/modes, MB | Codes with per-row64B alignment + metadata, MB |
|---|---:|---:|
| Direct POT8 |865.654|865.654|
| Direct linear6 |658.795|688.901|
| Direct POT6 |651.151|681.257|
| Fixed LL8/detail4 linear |519.058|519.058|
| Haar energy-t6 |693.372|700.213|
| Haar energy-t4 |601.525|607.710|
| Identity energy-t4 |710.914|719.398|

Row64B alignment is one declared access model, not an actual packet layout.
Continuous packing can be a stronger baseline. These columns exclude packet
directories, metadata-access transactions, read caches and producer staging.

Let M be original rows, R retained rows, G K256 groups, and Np output width
padded to128. If every nonterminal K boundary reads/writes SRAM partials,
dense result bytes are (2G-1)M*Np*4. An inverse fused after retained K sums but
before final dense storage costs2(G-1)R*Np*4 + M*Np*4. Storing transformed
outputs, reading them, then writing inverse outputs costs2G*R*Np*4 + M*Np*4.
The materialized variant needs a removed-row fraction greater than1/G merely
to beat the dense result-byte count.

Across all100 inputs, dense result traffic is6,668,390,400B. Haar t4 gives
5,647,495,168B fused (-15.31%) or7,285,125,120B materialized (+9.25%). If K
partials stay in the PE/local state, both dense and fused variants instead
write the same1,038,643,200B of final physical N128 vectors. There is then no
result-SRAM byte saving to claim. Valid unpadded outputs are counted separately.

The controller observes2,628,403,200 integer-square values across these100
inputs. Forward/inverse transforms add1,889,280,000/472,320,000 scalar additions.
Those primitive counts are not comparable gate-energy or cycle costs. The
square observer, exponent alignment, bounded raw tile, row tags, scatter,
inverse state and bandwidth must all be charged. An inverse output panel
needs4x4x128 FP32 values (8KiB) before buffering/ports. Output expansion can
make its fixed128-scalar port the bottleneck.

M-row elision avoids a dynamic K-coordinate weight gather, but does not
automatically reduce RHS fetches/programming. A schedule must process the
same K group across many local packets to preserve weight reuse. Encoding
must also happen at the producer if source writes are to shrink; applying
it after reading a raw tensor cannot save an earlier raw write. In particular,
this post-GRN representation does not remove the earlier pre-GRN intermediate
lifetime or its spatial-statistics dependency.

## Prior work and useful next discriminant

[Finder et al., WCC2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/81f19c0e9f3e06c831630ab6662fd8ea-Paper-Conference.pdf)
already combine input-dependent joint top-k wavelet compression, quantization
and compressed pointwise computation. The selection is genuinely live, not
simply an offline bit assignment. [Federici et al., STaMP, author v1](https://arxiv.org/html/2510.26771v1)
already apply sequence transforms and mixed activation precision with dynamic
ranges while leaving channel weights unchanged. [Yao and Chang, ASC](https://arxiv.org/html/2312.08176v1)
already choose representations from current ranges/outliers and cheap live
error measures in hardware. No claim is made that Haar, live ranges, mixed
precision or their generic combination is new.

The specific candidate is the directed integer source budget plus whole-row
elision and a realizable producer/receiver/memory schedule. Its novelty and
physical benefit remain unestablished. The next useful gate is a real bounded
packed representation with explicit directories, bursts, RHS reuse and fused
inverse/output-state schedule, compared against continuous dense6 packing and
PE-local K retention. More threshold tuning on these labels would not answer
that question. A second model and broader quality evaluation are also missing;
pointwise coverage here does not generalize to convolution-dominated decoders.

## Preserved evidence

The [complete seven-report capsule](statistics/2026-12-04-spatial-precision/README.md)
retains all states, unfavorable controls, source/input hashes and commands.
The final independent audit checks29,520 calls and507,780 saved certificate
records, reconstructs W8 preparation, recomputes metrics, verifies trace budgets
and derives the conditional ledgers. It does not independently rerun hidden
native activations. Exact-code/rational/impulse tests separately support the
local source certificate;19 affected numerical tests pass. No new weights,
images, GPU experiment, target cycle estimate or energy measurement was used.
