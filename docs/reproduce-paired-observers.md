# Current-region filter routing and integer observers

`scripts/sana_paired_observer_decoder.py` compares the original cached SANA
decoder, fixed F2, fixed SFC46 and explicitly selected observer formats. It
modifies eligible wide 3x3 convolutions; narrow layers retain the BF16-F4
control. Both source encodings and observer estimates are computed before
routing, but only the selected receiving matrix products execute. Actual output
errors are evaluation results, never selector inputs.

Use the pinned environment and strict engine library described in
[the Winograd reproduction guide](reproduce-winograd.md). Check out a committed,
clean source revision and initialize its engine submodule. No Python packages
are needed beyond the existing environment. The model must already be cached;
the runner uses `local_files_only=True`.

For example, after restoring native inputs and the matching old fixed-control
campaign, run from the experiments root into a new output directory:

```sh
.venv/bin/python scripts/sana_paired_observer_decoder.py \
    --inputs results/decoder-inputs-20261123 \
    --fixed-controls results/sana-discovery-sfc46-zero-row-decoder-20261202 \
    --engine-library deps/tensor-inference-engine/build-packed-checked/libtensor_inference_engine_torch.so \
    --observer-formats fp32 int8-r12 \
    --count 4 --tile-batch 64 \
    --output results/sana-integer-observer-trial
```

`--observer-formats` accepts unique entries from `fp32`, `pot`, `dyadic3`,
`int8-r12`, `int8-r16`, `int12-r12`, `ipot8-r12` and `ipot12-r12`.
The default remains `dyadic3 pot`.
The fixed and observer-format controls retain the same current source quantizer, products and inverse
transforms. Fixed controls prepare no observer and form no fractional residual.
Preparation uses immutable receiving weights, without activation calibration.
The current policy has rank one and margin one; neither is an accuracy guarantee.

## Integer arithmetic contract

`paired_integer_observer.py` rewrites the existing paired-error surrogate using
the source code and fractional quantizer residual. If `q` is an INT8 source
code, `s` its positive current K256 scale and `x` its unquantized transformed
value, `e=q-x/s` and `E=round(128*e)`. The encoder reuses its normalized FP32
values for E7 rather than dividing again. It checks `|q|<=127`, `|E|<=64`;
violations raise instead of clipping the observer input.

Each plane/K group stores separate power-of-two headers for two projection
coefficients and three triangular residual coefficients. After integer
coefficient products, two rounded components are squared and reduced.
Projection states are postscaled and summed across K groups **before** their
final square. Residual energies are postscaled and summed separately. The module
docstring defines the variables and complete expression.

| Format | Coefficient range | Component range | Worst-case residual sum over K256 |
| --- | --- | --- | --- |
| `int8-r12` | ±127 | ±2047 | 512×2047², fits signed INT32 |
| `int8-r16` | ±127 | ±32767 | 512×32767², requires signed 40 bits |
| `int12-r12` | ±2047 | ±2047 | 512×2047², fits signed INT32 |
| `ipot8-r12` | zero or signed powers 1..64 | ±2047 | 512×2047², fits signed INT32 |
| `ipot12-r12` | zero or signed powers 1..1024 | ±2047 | 512×2047², fits signed INT32 |

The executor uses Torch INT64 containers and checks the narrower bounds. It is
not a packed native kernel. Linear twelve-bit coefficients occupy actual INT16
storage. Both `ipot` formats store signed INT8 shift tags: zero represents zero;
tag ±k represents ±2^(k−1). Their header normalization limits the maximum numeric
coefficient to 64 or 1024, respectively. Coefficient rounding chooses the nearest
allowed nonnegative power (or zero), with ties toward the smaller value.
Group postscaling and state aggregation use FP32 in decoder trials; FP64 is an
explicit numerical-reference option in the standalone predictor. Signed shifts
round to nearest even; the second component uses one combined shift to avoid
double rounding.

For each padded source coordinate the explicit reference has five integer
coefficient products, two component squares, four additions/subtractions before
reductions, one source left shift and two rounded component shifts. Additional
K reductions, floating group operations, E7 formation and spatial weighting have
separate counters. Assertions and their synchronization costs are validation
overhead, excluded from these arithmetic expression counts. Padding is charged;
zero observer groups are not elided by this implementation.

In `ipot` formats, five coefficient products instead execute as five integer
shift/sign/zero controls. Both component squares, the additions, component
rounding and floating group work remain. The ledger reports zero coefficient
multiplications and separate control counts; it does not treat shifts or
metadata delivery as free. Descriptors execute directly as integer tags,
without per-coordinate floating coefficient decoding.

## Evidence and independent checks

The report pins source, checkpoint, engine-library and input hashes. Every
changed wide-layer call retains its actual boolean selection mask and both
estimated energies in an NPZ file. Prepared integer codes, headers and component
shifts have separate hashes and actual storage extents. E7 temporary storage is
reported separately from encoded source storage.

```sh
.venv/bin/python scripts/report_paired_filter_decoder.py \
    --campaign results/sana-integer-observer-trial \
    --inputs results/decoder-inputs-20261123 \
    --fixed-controls results/sana-discovery-sfc46-zero-row-decoder-20261202 \
    --output results/sana-integer-observer-audit
```

The independent NumPy auditor checks complete output arrays, per-input metrics,
decision rules, prepared extents and arithmetic ledgers. It does not regenerate
the observer estimates from full-graph activations or replay the receiving
products. Its call table separates integer products/squares from floating work.

The surrogate omits some channel correlations, so local actual errors can exceed
the fixed-F2 error even when its estimated error is lower. Validate complete
network outputs and task quality separately. Source transforms, quantization,
coefficient ports, temporary storage and mode handling remain costs; scalar
operation counts and issued array vectors do not prove energy savings. The
materialized batch does not establish a schedule fitting a shared 2MiB argument
store, and CUDA elapsed time is not target accelerator latency.

## Zero-group observer execution on frozen blocks

`paired_integer_gating.py` compacts active K256 groups before coefficient
products/shifts and component squares. The source quantizer can expose
`maximum > 0` using the maximum it already computes. A false flag must have
both source code `q` and fractional code `E` identically zero; validation rejects
an inconsistent flag. The encoder supplies the stronger actual-source-zero
condition. No extra receiving product is used.

Group postscaling runs only for active groups. The final state is restored to
the original layout before across-K reductions, preserving the dense arithmetic
order. The reference reports flag bytes/inspections, selected indices,
source/scale/descriptor gathers, zero-initialized buffers and scatters separately
from arithmetic. Diagnostic component arrays are retained in a dense layout;
this is an audit-oriented Torch reader, not a finite hardware storage schedule.
E7 formation still runs for every source coordinate. Flags occupy actual boolean
bytes in this reference; no packed one-bit storage saving is assumed.

After restoring an existing
[paired-observer capsule](../reports/statistics/2026-12-02-sana-discovery-paired-error-observer)
into `results`, replay its native source blocks from a committed clean checkout:

```sh
.venv/bin/python scripts/probe_integer_observer_gating.py \
    --campaign results/sana-discovery-paired-error-observer-20261202 \
    --formats ipot8-r12 int8-r12 \
    --output results/sana-discovery-integer-observer-gating

python3 scripts/report_integer_observer_gating.py \
    --campaign results/sana-discovery-integer-observer-gating \
    --parent results/sana-discovery-paired-error-observer-20261202 \
    --output results/sana-discovery-integer-gating-audit
```

The probe replays the containing encoder and requires unchanged source
codes/scales. It compares all dense and compacted integer states and floating
energies byte for byte, saving one copy of each equal array together with
metadata, fractional codes, flags and both ledgers. Every parent/source/factor
container and numerical-source revision is hashed. These are frozen local
blocks; the complete-decoder runner above currently uses its dense observer.

The independent NumPy auditor regenerates the source encoding, E7, flags,
descriptor quantization, integer group accumulators and components. It uses
ordinary integer coefficient products to audit shift execution. Only floating
postscaling permits a small explicit tolerance of eight FP32 machine epsilons
because NumPy/Torch reductions can differ. The frozen full-factor geometry is
an input to this audit; it is not reconstructed again from checkpoint weights.
No inference about task quality or energy follows from saved observer work.

## Matched shared-code-bank controls

The [discovery](../reports/statistics/2026-12-02-sana-discovery-shared-weight-bank)
and [followup](../reports/statistics/2026-12-02-sana-followup-shared-weight-bank)
capsules preserve complete five-path controls. Restore each capsule and its
linked fixed/native-input dependency into fresh directories. The archived
README supplies their exact audit paths. Producer tag
`snapshot/shared-receiving-bank-2026-12-02` identifies 8c9ffbea; independent
auditor tag `snapshot/shared-bank-audit-2026-12-02` identifies e9f6791f.

To regenerate discovery from a clean producer checkout and the same strict
engine library, add `--shared-weight-control`:

```sh
.venv/bin/python scripts/sana_paired_observer_decoder.py \
    --inputs results/decoder-inputs-20261123 \
    --fixed-controls results/sana-discovery-sfc46-zero-row-decoder-20261202 \
    --engine-library deps/tensor-inference-engine/build-packed-checked/libtensor_inference_engine_torch.so \
    --observer-formats ipot8-r12 --shared-weight-control \
    --count 4 --tile-batch 64 \
    --output results/sana-shared-bank-trial
```

Each auto path gains a matched shared-bank case. Actual INT8 code equality is
checked once during weight preparation; mismatches stay independent. The bank
has logical plane maps, static RHS panel flags and separate original scales.
Only selected receiving dots are row-fused. Original epilogues, K order and
inverse shapes remain unchanged, and the runner requires actual output/policy
byte equality before completing this control.

The NumPy complete-decoder auditor above also accepts these five-path trials.
It checks saved physical/logical plane hashes, maps, payload extents, per-epoch
request unions and selected copy/cost fields. Code/zero flags are recorded inputs
to that audit, not regenerated from full operands. Cold requests are conditional
on the epoch residency model. Actual gathers/conversions and source concatenation
are separate costs; no finite-buffer schedule or energy saving is implied.

The newer `--stream-shared-inverse-control` option requires the shared-bank
control and producer tag `snapshot/streamed-shared-inverse-2026-12-02`. It adds
a separate spatial-inverse case that changes FP32 summation. Its comparisons
measure output differences and downstream policy/work changes; they do not
require byte equality with the materialized inverse. This option is outside the
published five-path controls above.

## Offline matched-routing diagnostic

The complete [one-input streamed-inverse screen](../reports/statistics/2026-12-02-sana-streamed-inverse-smoke)
retains a failed exploratory numerical gate. Similar image PSNR against the
native output did not imply small differences between the two approximations.
It is not a task-quality or energy result.

Add `--frozen-reference-control` together with `--shared-weight-control` and
`--stream-shared-inverse-control` to separate policy feedback from other
numerical effects. For one observer format, the runner executes seven cases:
original, fixed F2, fixed SFC46, independent auto, materialized shared-bank auto,
live streamed inverse, and streamed inverse with reference choices. The last
case replays only the materialized shared-bank selection masks from the same
completed campaign. It still recomputes source transformations, source ranges,
quantization, both observers and selected receiving products on its own current
activations. No reference activation or output is substituted.

`reference_policy.py` binds each mask to its recorded full call index, layer,
input/output geometry and container hash. Replay must consume every region and
call. The evidence saves both the actual `selected_sfc46` mask and the
`live_selected_sfc46` mask that the current observer would choose. Per-call and
case metadata identify the offline intervention and count disagreements. Replay
storage, hashing and host comparisons are evaluation overhead, not a proposed
hardware controller or a per-network calibration procedure.

The same NumPy auditor binds forced choices to the earlier independently
checked case, checks current live masks against their current saved estimates,
and audits work using the choices actually executed. Its summary compares the
frozen control with both materialized and live-streamed outputs. These are
conditional interventions: interactions between quantization, accumulation and
routing prevent interpreting their differences as additive causal percentages.
