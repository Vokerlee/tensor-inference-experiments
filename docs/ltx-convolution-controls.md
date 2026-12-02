# Local encoded-convolution controls from native captures

`ltx_convolution_controls.py` consumes an independently audited native LTX
capture and evaluates the five methods in
[convolution3d-runtime](convolution3d-runtime.md). It requires a matching complete
capture audit, declared weight ownership and clean committed numerical sources.
The reference is FP64 valid convolution on the captured native operand views.

Restore the [native evidence capsule](../reports/statistics/2026-12-02-ltx-native-convolution-captures)
and reconstruct its fixed owned weights first. Then, for example:

```sh
python scripts/ltx_convolution_controls.py \
    --capture results/ltx-native-restored/ltx-bitchecked-native128-20261202 \
    --parent results/ltx-native-owned128 \
    --capture-audit results/ltx-native-restored/checks/fresh-native128-audit.json \
    --backend engine --device cuda \
    --library deps/tensor-inference-engine/build/libtensor_inference_engine_torch.so \
    --output results/ltx-convolution-controls
```

The engine library must be built locally; its complete binary hash is recorded.
`--expected-library-sha` can additionally enforce a specific existing binary.
Canonical development checks used engine source
`8fbecbeac946c262f0303931fe53df7490d1ae18`. A rebuilt binary or a different device
is not assumed to be byte-identical. `--backend torch --device cpu` selects an
explicit CPU numerical oracle; it does not measure an accelerator.

`--limit` selects a nonempty prefix of calls for development checks.
`--schemes` declares the methods to evaluate without treating duplicate methods
as independent cases. Each method prepares its weights once per sampled call.
Both original/default and temporal-factorized inverses reuse the same hybrid
receiving products. No output-error label selects a path at runtime.

## Stored evidence

Every completed sampled call stores FP64 reference/native/quantized outputs,
per-region squared errors, current encoded activation codes/scales/activity
flags, receiving plane products and inverse descriptors. Reports retain source,
checkpoint, binary and native-audit identities, explicit physical-K/N geometry,
conditional zero windows and actual array payloads. Metrics include pooled SSE,
relative RMS and the largest sampled-region relative RMS.

Compact mode binds the fixed encoded weight codes/scales by dtype, shape and
C-order value-byte hashes. It omits those large reproducible arrays.
`--save-operands` additionally stores them for standalone NumPy integer-dot
replay. An independent checker must receive full operands or regenerate and
verify the exact encoded weight identities. File integrity alone does not
establish numerical validity, and compact evidence alone is not standalone
integer-dot replay data.

This evaluates local sampled regions, with biases added in FP32 before comparing
to FP64. It does not execute a modified full decoder or evaluate generated-video
quality. Incomplete temporal/spatial tails are outside these common-region
controls. Transform/quantizer materialization, prepared weights and conditional
issue counts do not measure SRAM accesses, scheduling, physical cycles or energy.
