# Complete LTX projection controls

`ltx_adaptive_projection.py` executes the complete denoising trajectory and VAE
decode. Inputs are a byte-checked native capture, native positive/negative prompt
tensors, a fixed-weight local projection probe and its independent audit. Every
report names its checkpoint, source commits and input/report hashes. Models are
loaded only from the pinned local cache; no download is performed.

## Matched numerical cases

| Case | Receiving weights | Activations and receiving shape |
|---|---|---|
| `original` | Native | Original monolithic BF16 linear calls |
| `w8-a16` | Fixed W8/POT values, stored exactly in BF16 | Original monolithic calls |
| `w8-panel-a16` | Same fixed values | A16, bounded row batches and N128 panels |
| `w8-a8-rne` | Same fixed values | Uniform contained INT8/POT, nearest rounding |
| `w8-a8-sr16` | Same fixed values | Uniform contained INT8/POT, finite stochastic rounding |
| `w8-adaptive` | Same fixed values | Current residual-gate/range bound selects A8 or A16 per row/panel |
| `fp8-a16` | Fixed E4M3/POT | Original monolithic BF16 activation calls |
| `fp8-panel-a16` | Same fixed FP8 values | Explicit receiving backend with BF16 activations |
| `fp8-a8` | Same fixed FP8 values | Uniform E4M3/POT current activation groups, nearest-even |

Only the48 FFN output and48 self-attention output projections are changed.
All other model operations initially retain their native implementations. Fixed
weight preparation uses checkpoint values, without activation calibration. Biases
remain unchanged. The monolithic/panelized A16 comparison measures receiving
kernel-shape effects separately from activation approximation.

These are **operand-only** controls: low operands are dequantized to BF16, and
the selected BF16 backend performs the receiving products. They do not emulate packed
integer readers, INT32 K256 partials, FP32 partial rescaling or hardware stores.
Those require additional matched numerical controls. The engine is not implicitly
replaced by a hardware timing model.

## Source scale-format controls

For `w8-a8-rne`, `--activation-scale-format` selects `pot` (the unchanged
default), `dyadic3` or `linear`. All use symmetric INT8 codes and current K256
source maxima. Fixed receiving weights remain the same audited W8/POT values;
no activation calibration or network-specific scale search is introduced.

`dyadic3` uses a power-of-two exponent and a three-bit normalized mantissa.
`linear` uses the smallest FP32 value containing `maximum/127`. Both reuse
the established [scale-format references](../scripts/block_scale_formats.py).
Their scale preparation currently uses FP64. This is a numerical baseline,
rather than a claimed cheap target reciprocal or scale implementation.

For example, add the following options to the paired invocation:

```sh
--case w8-a8-rne --activation-scale-format linear
```

The software reconstructs operands by FP32 multiplication followed by the
original source-storage cast. General-scale integer grids are usually not
exactly representable in BF16, so this path includes additional BF16 rounding.
Separate the ideal integer grid, this operand surrogate, and an explicitly
declared INT32-partial/FP32-rescale model before interpreting a hardware result.
Integer zero codes reconstruct positive zero; a floating RNE reference may
preserve negative zero. A smaller scale also need not improve every fixed
vector because grid alignment changes.

General scales are currently restricted to uniform RNE controls. They cannot
inherit the POT stochastic policy's probability/arithmetic contract. The saved
case and each receiving call name their scale format; the independent full-case
auditor checks format membership and disjoint work. It inherits the actual
observed maxima and encoded source values, as for the existing operand controls.
Headers, scale conversion, output rescaling, physical traffic and energy remain
separate costs.

## Live decisions and disjoint receiving work

For adaptive execution, the wrapper reads the current branch gate and carried
residual before the last projection, and observes current source ranges. Modified
outputs feed subsequent model computations. Native recorded masks are never
replayed as the deployed policy.

Each output panel partitions source rows into complementary A8 and A16 subsets.
Each subset is multiplied once and scattered to its original output coordinates.
The sum of executed receiving MACs must equal the original matrix's MACs. The
wrapper does not calculate both complete outputs and choose afterwards. Gathers,
compaction, panel launches and simultaneous source representations still cost.

The initial gate adapter supports an invocation-wide broadcast gate. It rejects
per-token or differing per-batch gates instead of silently sharing statistics.
Policy statistics retain FP64 for comparison with the numerical reference; this
is not an outward-rounded target implementation. A local residual-relative budget
and row failure probability do not certify final network accuracy.

## Random streams and retained evidence

Activation RNG is separate from the pipeline's initial/decoder noise generator.
Seeds depend on step, projection name and row-batch coordinate. Skipping a whole
unused batch therefore does not shift later activation streams. A used batch
currently generates codes for fallback rows too; generated/useful RNG counters
are reported separately. Hardware counter-based skipping and ideal statistical
independence are not established by this prototype.

Sequential CPU offload keeps the13B model within the research machine's GPU
memory. Parent prehooks may see meta parameters: the wrapper reads gates only
inside the consuming projection, after the parent has been materialized. It
intercepts Accelerate's loaded leaf forward and restores all hooks/forwards on
exit. Fixed weights are prepared before enabling offload.

Each case preserves all50 latent states, decoded frames, per-call counters and
policy grids/masks when relevant. The original case must reproduce every native
latent byte. Metrics against native and fixed-weight references are paired
latent/pixel fidelity, not distributional generation-quality benchmarks. GPU or
CPU-offload execution time is not target accelerator latency/energy.

## Invocation

Run `original` first, then `w8-a16`. Supply their completed output directories as
references to subsequent cases. Sources must be committed before execution:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/ltx_adaptive_projection.py \
    --case w8-adaptive \
    --capture "$TASK_NATIVE_CAPTURE" \
    --prompt "$TASK_NATIVE_PROMPT" \
    --probe "$TASK_LOCAL_PROBE" \
    --probe-audit "$TASK_LOCAL_AUDIT" \
    --reference-case "$TASK_NATIVE_CASE" \
    --weight-baseline-case "$TASK_WEIGHT_CASE" \
    --output results/ltx-adaptive
```

The six inputs are complete evidence directories. Matching report hashes are
checked before running. A different prompt, seed or geometry needs its own
matching native reference; the wrapper does not silently compare unrelated runs.

For memory-bounded video decoding, supply `--vae-tiling` to **every** paired
case, including `original` and `w8-a16`. This explicitly enables spatial tiles
of256×256 sample pixels with224-pixel strides and temporal tiles of16 sample
intervals with8-interval strides. The installed LTX decoder includes the causal
endpoint frame in each temporal chunk. Both spatial and framewise flags are set;
Diffusers0.35.2 `enable_tiling` alone does not enable temporal splitting. The
actual requested configuration is recorded and compared before loading models.
Tiled pixels are not asserted equivalent to untiled pixels. Tiling is a matched
research execution setting, not a proposed accelerator speed improvement.

## Prepare inputs from the local checkpoint

Native text encoding, native trajectory capture, numerical discovery and
independent replay are separate commands with explicit output directories:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/capture_ltx_prompt.py \
    --prompt "A red ceramic teapot on a wooden table, soft daylight, detailed photograph." \
    --output results/ltx-native-prompt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/capture_ltx_projection.py \
    --prompt results/ltx-native-prompt \
    --output results/ltx-native-projections
OPENBLAS_NUM_THREADS=4 python scripts/probe_ltx_projection.py \
    --capture results/ltx-native-projections \
    --output results/ltx-local-probe
OPENBLAS_NUM_THREADS=4 python scripts/audit_ltx_projection.py \
    --capture results/ltx-native-projections \
    --probe results/ltx-local-probe \
    --output results/ltx-local-audit
```

All commands use the pinned existing checkpoint and accept `--checkpoint` for
an explicit local directory. They never fetch model weights. Capture geometry,
schedule, source-row sampling, stochastic draw count and seed have explicit CLI
options; defaults reproduce the nine-frame256px,50-step discovery case. The
native capture repeats the complete trajectory after removing its observation
hooks, requiring identical bytes at every step. Modified-generator cases use
the four completed outputs as their validated inputs.

## Source representation and receiving arithmetic controls

`--selection-granularity row` allows A8 only when every N128 panel of the current
source row passes its local bound. Otherwise the entire row remains A16. This
restricts the accepted set and avoids retaining two encodings for a mixed row;
it does not improve the confidence bound or guarantee final model quality.
The default `panel` mode permits mixed fanouts. Their receiving-vector count and
source representation inventory can favor different choices. Neither alone is
an energy model. Output-panel groups also need an explicitly priced memory and
receiving schedule before claiming a benefit.

`--selection-granularity row-bound` instead constrains the complete row's
gated contribution relative to the complete carried-residual row. This is a
different local contract, rather than a relaxed test pretending to preserve
every panel's previous budget. The concatenated receiving matrix has a trace
equal to the sum of panel traces; its squared spectral norm is bounded by the
sum of panel squared-norm bounds. The existing quadratic-tail bound therefore
uses the row failure budget directly, without dividing it among panels. All
earlier arithmetic, ideal-RNG and final-network limitations remain applicable.
See [the numerical contract](stochastic-projection-risk.md) for the established
inequality and its assumptions.

Gate-weighted panel coefficients collapse once per invocation to one value per
K group and one spectral scalar. With G K groups and P output panels, weighted
risk products per source row decrease from G×P to G. Source-range observation
still reads K values and the carried-residual norm still reads N values per row.
Neither this operation count nor row acceptance establishes target throughput.

For uniform modes and row-wide decisions, source row gathers are materialized
once per bounded batch and reused across output panels. Per-panel adaptive
decisions retain separate groups for each panel. The recorded
`materialized_source_gather_values` counts these explicit wrapper copies;
monolithic native calls have no such gather. It is not a physical SRAM or
kernel-internal read counter. Source encoding, RNG, output scatter, RHS format
handling and actual buffer residency still require separate accounting.

`--receiving-backend engine-bf16linear --engine-library PATH` uses the existing
engine BF16 GEMM, FP32 bias addition and final BF16 rounding. The alternative
`ordered-k128linear` uses the existing explicit K128 FMA/reduction contract with
one accumulator. Both are numerical controls with dequantized operands. The
library fingerprint and clean engine source revision are recorded; a source
revision beside a binary is not a reproducible-build certificate. Monolithic
`original` and `w8-a16` remain native Torch controls.

## Uniform FP8 comparison

FP8 cases use fixed checkpoint-only E4M3/POT weights, with one scale per
K256×N128 tile. `fp8-a16` separates this weight change from activation encoding;
`fp8-panel-a16` measures explicit-backend shape effects before interpreting
`fp8-a8`. Supply `fp8-a16` as `--weight-baseline-case` for the other FP8 cases.
Mixed references using the INT8 weight baseline are rejected. Activation scales
come from the current K256 source groups; conversion is nearest-even and needs
no activation calibration or stochastic random stream. The FP8 uniform control
does not reuse risk bounds prepared for INT8 weights.

The E4M3/POT operands must be exactly representable in BF16 storage or the run
fails. Source tails and weight tiles are padded for scale observation and then
trimmed. Source/weight formats, scale identities and fixed-weight identities
are recorded. Saved-evidence audits check the uniform format contract and
recompute work counters; they do not replay all FP8 codes. Separate conversion
tests use an independently enumerated E4M3 table, including midpoint ties.

This target-matched K256 baseline is not an implementation of NVIDIA's
128-value blockwise or32-value MXFP8 recipes. Those use different scale groups
and require additional controls and scale-reconciliation accounting. The BF16
receiving backend does not emulate native FP8 partial accumulation or packed
reads. Equal eight-bit code widths do not establish equal energy or storage
traffic after headers, alignment and dataflow costs.

Before interpreting adaptive changes, compare panelized A16 with other A16
receiving shapes and test row-compaction/N-panel invariance for the selected
backend. Eight backend checks cover tails, bias, row permutations and K16384;
both native contracts produce identical BF16 bytes across these tested
partitions. This is measured coverage, not a proof for arbitrary shapes.

`--receiving-layout row-wide` executes each precision subset once across all
output columns, instead of a separate Python/GPU call for each N128 panel. It is
available for explicit A16 and uniform A8 controls and for row/row-bound adaptive
selection; panel-dependent adaptive masks are rejected. The engine still tiles
the receiving matrix internally. `receiving_products` counts GPU calls, whereas
N128 windows, MACs and proposed K128/K256 vector counts retain their original
physical geometry. This execution aid does not permit giant target matrices or
establish a target latency reduction. Native tests compare actual BF16 bytes for
both K4096 and K16384 with N4096, including stochastic mixed row groups. A matched
full-network A16 control remains necessary when interpreting modified runs.

## Independent saved-evidence audit

Run the NumPy/stdlib auditor on a complete case with all its paired references:

```sh
OPENBLAS_NUM_THREADS=2 python scripts/audit_ltx_adaptive_projection.py \
    --case "$TASK_ADAPTIVE_CASE" \
    --capture "$TASK_NATIVE_CAPTURE" \
    --reference-case "$TASK_NATIVE_CASE" \
    --weight-baseline-case "$TASK_WEIGHT_CASE" \
    --output results/ltx-adaptive-evidence-audit.json
```

It checks file hashes, recorded source commits, complete step/target inventories,
saved risk masks, coordinate seeds, disjoint work, all trajectory metrics and
paired decoded-frame metrics. It also recomputes a nominal dual-source inventory:
INT8 for rows with any low panel, BF16 for rows with any high panel. This excludes
headers, alignment, memory ports and actual Torch allocations. The auditor
inherits the observed bounds and executed native/receiving mathematics; it does
not replay source codes or certify the statistical RNG assumptions. Preserve the
original probe audit as separate evidence of the source quantizer contract.

## Reusing an existing RMS producer statistic

`--residual-statistics producer-rms --selection-granularity row-bound` enables
an experimental alternative to recomputing the carried residual's squared norm.
Use `w8-panel-a16` first, with the explicit receiving backend and the existing
`w8-a16` weight baseline. This control must preserve every paired latent state
and decoded frame byte or it fails. Then use the same options with
`w8-adaptive`, keeping the same activation seed, row batch, decoder and references.
Uniform activation cases and panel-relative budgets reject this statistic mode.

The adapter observes the original pinned Diffusers RMSNorm square and mean;
it does not execute another normalization. Norm1 supplies the self-attention
branch's carried residual statistic. Norm2 supplies the FFN residual after
cross-attention, rather than reusing the block's earlier input. Each observation
is consumed once and bound to the exact tensor object, storage layout and Torch
version counter. Ordinary in-place changes, altered row mapping, stale statistics
and unversioned inference tensors are rejected. Direct `.data` or external
pointer writes are outside this contract.

In this mode, the generation call creates ordinary versioned tensors under
`inference_mode(False)` and `no_grad()`. Gradients remain disabled. The original
control mode retains its existing inference-mode execution. The mandatory A16
comparison therefore checks both observation and this execution-context change.
Settings record the selected statistic source and tensor-version mode.

The numerical contract assumes exact normal FP32 squares of BF16 values,
a power-of-two row width `N`, ordinary positive FP32 reduction/division with
at most `N+2` rounding operations, and no unreported intermediate overflow.
With `u = 2^-24` and `gamma_t = t*u/(1-t*u)`, a coefficient strictly below
`N/(1+gamma_(N+2))`, followed by a downward FP32 product adjustment, gives a
conservative lower squared norm from the observed mean. This uses the standard
**deterministic** rounding bound, not an independence assumption about
normalization rounding; see [Higham and Mary, equations (1.1), (1.2) and
Lemma 2.2](https://eprints.maths.manchester.ac.uk/2731/1/paper.pdf).
The coefficient and final adjustment have explicit FP32 boundary tests.

Rows outside the normal domain or with nonfinite/overflowing statistics keep
BF16, including when a zero risk bound would otherwise pass. The implementation
never inverts a rounded reciprocal RMS to recover the norm. This lower budget
can reject extra low-precision rows; it cannot preserve the old per-panel
relative-error constraints, and no complete-network quality guarantee follows.
The ordinary FP32 contract still needs verification for any actual target unit.

Saved evidence includes `rms_mean`, `rms_lower`, `rms_valid`, producer fingerprint,
source shape and the completed version check. The NumPy auditor independently
replays lower-budget arithmetic, validity-dependent fallback and work counters.
Actual means, domain flags and source binding remain inherited for complete
runs; local probes with saved original rows can check the domain separately.

`residual_norm_read_values` counts the additional residual values read by the
consumer's norm observation. It is zero in producer mode.
`producer_statistic_rows` and `producer_domain_values_checked` separately record
exported rows and cells covered by domain checks. These are semantic work
counts, not physical memory transactions. The prototype performs additional
flag operations and extends the lifetime of producer intermediates. A future
fused implementation must price those checks, statistic storage, descriptors
and ports before claiming reduced traffic or energy. This is a potential
component of a precision controller, not an established standalone energy gain.

## Reproduce local source-scale and receiving-arithmetic comparisons

The portable native-row experiment separates three effects: quantization on the
ideal INT8 grid, reconstruction into BF16 operands, and a declared integer-partial
receiving calculation. It accepts completed native capture/probe/audit directories
and the already cached checkpoint. By default it selects the first and last
captured blocks; `--blocks` selects explicit available block numbers. Every native
invocation of each selected receiver is included. This is a sampled native-trajectory
experiment, rather than a changed-generator evaluation.

```sh
OPENBLAS_NUM_THREADS=2 python scripts/probe_ltx_source_scales.py \
    --capture "$TASK_NATIVE_CAPTURE" \
    --probe "$TASK_LOCAL_PROBE" \
    --probe-audit "$TASK_LOCAL_AUDIT" \
    --output results/ltx-source-scales
OPENBLAS_NUM_THREADS=2 python scripts/audit_ltx_source_scales.py \
    --capture "$TASK_NATIVE_CAPTURE" \
    --probe "$TASK_LOCAL_PROBE" \
    --probe-audit "$TASK_LOCAL_AUDIT" \
    --evidence results/ltx-source-scales \
    --output results/ltx-source-scales-audit
```

Both commands accept `--checkpoint` for an explicit local snapshot and `--threads`
for CPU thread count. Existing output directories are refused. No download occurs.
Sources must be committed before recording evidence.

For each source format, preserved arrays contain integer codes, scales, activity,
ideal and BF16-reconstructed sources, FP64 receiving references, signed INT32 K256
partials, the FP32 accumulator and the final BF16 output. The declared arithmetic
converts each partial to FP32, multiplies by its source scale and then its W8/POT
weight scale, adds K groups in ascending order, adds bias and rounds to BF16.
It is an explicit numerical control, not an implementation of the current BF16
CUTLASS receiver or an assertion about a target device. FP64 reference products
are offline measurements and are not proposed extra deployed matrix products.

The independent auditor does not import candidate scale selection, source encoding
or receiving-product implementations. It uses exact rational containment tests,
an enumerated dyadic mantissa codebook, INT64 products and explicit FP32 rescaling.
It checks parent/source fingerprints, complete selected call coverage, checkpoint
weights and biases, array hashes, scalar metrics and row aggregates. POT signed-zero
reconstruction is checked separately from integer zero codes.

Per-row squared errors are gated at the receiving branch. Their absolute sum over
receivers with different magnitudes is a corpus summary, not a universal quality
score. A smaller source step need not improve every fixed vector. Final-network
quality, scale metadata, reciprocals, output rescaling, physical traffic, target
cycles and energy require separate comparisons. The scale formats themselves are
established baselines; this experiment makes no new quantizer claim.
