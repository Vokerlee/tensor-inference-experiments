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
All cases retain the same current source quantizer, products and inverse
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
