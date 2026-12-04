# Current channel-gain placement across an integer receiving operator

Actual integer receiving arithmetic confirms a shape-dependent tradeoff between
current activation processing and current weight preparation. Strong post-GRN
controls weaken the aggressive early-compression case. An early INT8 alternative
retains about half the BF16 pre-barrier source volume, but no whole-model quality
or physical-efficiency result has been established.

## Defined comparison

X has M spatial rows and C channels; W8 is the shared fixed reconstructed N-by-C
weight and b the receiver bias. Original current norm statistics give the channel
gain a=1+gamma*n and fixed GRN bias beta. Algebra permits applying a on activations
or on weight columns. This placement principle is established in
[StyleGAN2, Section2.2 and AppendixB](https://arxiv.org/html/1912.04958v2).
No novelty is claimed for associativity or live weight modulation alone.

Early source S is either directly coded X or coded spatial coefficients U*X.
The activation-side path scales S, requantizes retained rows to current A8,
and executes integer products against W8. The weight-side path uses S's EXISTING
integer codes/scales and freshly quantizes W8*diag(a) in transposed orientation.
It does not pretend the old weight codes or scales remain exact. A fixed beta
projection uses ORIGINAL W8 once; it and b are added in the original domain
after the inverse. Moving beta through newly modulated weights would be wrong.

The real affine identity is not native FP32 bit identity. Collapsed FP32 arithmetic
has maximum local receiver relative L2 3.831e-7 versus the ordered native GRN
reference. Fixed W8 alone has pooled local error0.002390 versus native weights.
Quantized cases below use the SAME native-GRN/fixed-W8 reference, whose identity
matches exactly between the early and post studies.

Original pre-GRN source modes are replayed unchanged, not selected by receiver
results. Each of eighteen native operators starts from the same existing224px
image trajectory.216 early receiving cases and54 strong post controls are local
experiments, not270 samples or a consistent modified neural-network execution.

## Local errors and retained representations

The early table pools squared receiving errors and reference energies across
those eighteen local invocations before taking their square-root ratio. This
is not classifier accuracy, network-output error or a population estimate.
Retained bytes are summed encoded source volumes before the norm barrier;
maximum B is the largest single retained source, excluding scratch/statistics.

|Early source|Sum retained B|Maximum retained B|Activation-side local relative L2|Weight-side local relative L2|
|---|---:|---:|---:|---:|
|raw5|5444544|765184|0.071165|0.071081|
|raw6|6515904|915712|0.036176|0.035539|
|raw8|8660928|1216768|0.013031|0.009207|
|basis8|8660928|1216768|0.012906|0.008952|
|basis-joint-t4|4714240|628032|0.092022|0.091705|
|basis-joint-t6|5861184|796096|0.034901|0.033868|

Post controls retain BF16 before the barrier, collect the same original norms
before lossy storage, apply ordered GRN and directly quantize its output. Their
pre-barrier source volume is17160192B summed and2408448B at the largest operator.
Final normalization/encoding can be fused with consumption; the optional stored
post-norm stream is not automatically an extra materialized tensor or spill.

|Post-GRN control|Pooled local relative L2|Optional stored post-norm stream B|
|---|---:|---:|
|BF16 retention + post5|0.056217|5444544|
|BF16 retention + post6|0.031694|6515904|
|BF16 retention + post8|0.010095|8660928|

Early t4 has larger local error than post5 (about0.092 versus0.056), despite
its smaller retained source and the parent's12.654% potential receiving MAC
removal. T6 weight-side has error0.03387 versus post6 0.03169, and only0.756%
potential MAC removal. Neither is a quality-matched win. All actual integer
receiving outputs now reflect the retained rows, rather than only a MAC count.

Early raw8 weight-side has pooled error0.00921 versus post8 0.01010 and retains
8660928B before the barrier instead of BF16's17160192B. Its largest source is
1216768B instead of2408448B. This is a local retention/error tradeoff worth
keeping; it does not prove a task benefit. The aggregate hides layer variation:
early weight-side raw8 errors exceed post8 at stages0/1, while stages2/3 are
lower. Basis8 slightly improves the early pooled number but adds transform/
inverse work and removes no rows. Direct early8 is a necessary strong comparator.

## Preparation work and context traffic

|Stage|M/N|Activation gain values, raw8|Current weight gain/quantized values|Declared prepared weight-context B|
|---|---:|---:|---:|---:|
|0|32.666667|3612672|110592|199680|
|1|4.083333|1806336|442368|599040|
|2|0.510417|2709504|5308416|5391360|
|3|0.063802|451584|7077888|7188480|

Counts are valid scalar values, not cycles or energy; prepared contexts include
K256/N128 padding and4B weight steps. On stage0 the weight-side gain work is
about32.7 times smaller; on stage3 it is about15.7 times larger. Retaining fewer
activation rows reduces activation-side work further, but not current weight
preparation. Applying weight-side gains everywhere increases gain/recode work
across these operators:12,939,264 weight values versus8,580,096 activation values.

A static shape-only choice of weight-side at stages0/1 and activation-side at
stages2/3 reduces raw8 gain multiplications to3,714,048 in this local replay, but
its pooled error0.012842 exceeds post8. This is a diagnostic assembly of already
measured local cases, not a new executed network, selected policy or guarantee.
Both accuracy and costs therefore need an explicit combined decision.

The early-stage dynamic contexts total798720B under the declared padded format;
reading their original logical W8/steps covers599040B. These numbers do not
automatically add that many bytes relative to a cold static-weight schedule,
which also programs weights. Conversely, resident static weights can be reused
across inputs and a dynamic preparation can destroy that reuse. Weight input
reads, current range acquisition, recoding, local buffering and programming
bandwidth must be scheduled, including batch/context lifetime. No such hardware
schedule or energy model is established by this CPU experiment. Output traffic,
source decoding and any inverse arithmetic also remain costs.

## Weak constant-group shortcut and next decision

A separate analytical screen replaces all channel gains in each K256 group by
its norm-weighted least-squares constant. For original spatial channel norms g,
the constant is sum(g_c^2*a_c)/sum(g_c^2); its minimized source residual is
sum(g_c^2*(a_c-t)^2). All constants and energies are preserved in the capsule.
The FP64 relative source gain-approximation errors range0.346–0.857 on these
operators. Gains cross zero and reach12.114; they cannot be treated as almost
one or as an exact shared scalar. This weak shortcut was not given a new
receiving/task run; downstream cancellation has not been measured for it.

The next numerical gate is a paired whole-model modification of both GRN and
its receiver, with ordinary BF16-retained post5/6/8 and direct early8 controls.
Original current statistics must be recomputed for the ACTUAL modified trajectory;
independent native local cases cannot substitute for that. Before hardware
claims, compare dynamic weight preparation and retention against fused ordinary
post-normalization quantization and static-weight context reuse. A pure wavelet
identity or a scalar-work count is insufficient to select the contribution.

## Evidence and limits

[All reports, prepared weights, errors, traces and reproduction instructions](statistics/2026-12-04-grn-gain-placement/README.md)
are retained. Independent auditors rebuild both operand encodings/weight steps
and reproduce every one of270 receiving outputs and all saved row/channel
errors bytewise using exact FP64 integer dots plus explicit FP32 rescaling.
The pinned framework defines native references and bias projection; the producer
integer oracle and encoding helpers are not imported by the auditors.

26 affected tests pass, including an installed-framework evidence handoff with
all15 early/post receivers. Sequential bounded offline CPU jobs peaked at
876424/875248KiB for gain comparison/audit and809100/811860KiB for post controls.
No GPU, download, new model, target latency or energy measurement was used.
