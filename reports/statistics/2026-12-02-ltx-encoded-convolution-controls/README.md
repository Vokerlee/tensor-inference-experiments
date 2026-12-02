# Sampled encoded LTX convolution controls

Five fixed convolution algorithms on the same captured native input regions and
weights of LTX-Video 0.9.7-dev, revision
`2101082f5eb5540770a2df43747feadb6f69b889`. One nine-frame media-test clip is
encoded/decoded at 128×128; 45 native Conv3d operations are sampled. Common output
regions are 2×4×4, with up to eight sampled regions per call. This is local
numerical evidence, not a modified complete decoder or generation-quality test.

Each algorithm uses current transformed-activation ranges, symmetric INT8 codes,
FP32 scales, proposed K256/N128 receiving groups and an FP32 inverse. Fixed
transformed weights are prepared separately; no per-network activation
calibration is used. A second temporal-factorized inverse reuses the hybrid's
same receiving products. Actual products use the strict engine implementation
at `8fbecbeac946c262f0303931fe53df7490d1ae18`, binary SHA256
`8aead96d8971cf451966408a59cae6214aefac6564060fa5006d4988c1bb838a`.
Integer-valued BF16 products serve as a numerical oracle for bounded INT8 dots;
the proposed INT8 mode is not inferred from the target's FP8 dimensions.

## Observations

Counts below sum the **sampled regions**, not every region of the full decoder.
RMS statistics summarize 45 per-operation relative errors against FP64 valid
convolutions; an unweighted median is not a network/task metric.

| Algorithm | Dense N128 partial vectors | Conditional zero-gated vectors | Median local relative RMS |
|---|---:|---:|---:|
| Direct im2col | 1,010,688 | 813,476 | 0.005256 |
| Spatial F2 | 454,656 | 454,656 | 0.007288 |
| Spatial SFC46 | 326,784 | 326,784 | 0.007415 |
| Full3D F2 | 311,296 | 311,296 | 0.009050 |
| Temporal F2 × spatial SFC46 | 223,744 | 223,744 | 0.009279 |

Conditional zero flags describe possible skipped windows; the baseline does not
execute that gating. The hybrid has lower local relative RMS than spatial SFC46
in only 3 of 45 operations. Fewer issued vectors alone therefore do not choose a
universally better algorithm. Transforms, weight representations, buffer
lifetimes, data movement and whole-model effects remain separate requirements.
Known filtering identities and these fixed baselines are not novelty claims.

## Preserved evidence and checks

The capsule contains the complete 45-call compact campaign and independent audit,
all output/reference/error arrays, activation codes/scales/zero flags, receiving
products and inverse descriptors, plus logs and regression sources. Fixed
encoded weight arrays are omitted; every one has a dtype/shape/raw-value hash.
Native inputs and original checkpoint identities are in the separate
[native capture capsule](../2026-12-02-ltx-native-convolution-captures).

The independent NumPy/stdlib audit passes 297,027,584 bounded INT32 dot results,
2,666,496 FP64 reference values and15,998,976 inverse output values, including
both hybrid inverse graphs. FP32 inverse checks use an explicit gamma4096
absolute rounding envelope; FP64 reference checks use gamma(4K+8).
The inverse envelope does not reproduce vendor floating reduction trees.
A second complete audit passes after fresh restoration of both capsules, using
checkpoint-rehydrated native weights and fingerprint-checked external encoded
weights; its report and log are retained.

Regression against the original preserved GPU runs matches 585 output/reference/
error arrays byte for byte, 450 encoded weight identities, and 810 local metric
values exactly. A separate native-output metric differs by at most
4.34e-19 because its original NumPy/global and current Torch/per-region reductions
have different summation orders. The initial overly strict comparison failure
and corrected comparison source/report are retained. The modular runtime's
separate 45-operation regression matches 1,935 encoded/product/output arrays.
The auxiliary three-operation full-operand run and audit reports are retained;
its redundant full operand containers are not part of this compact capsule.

## Reproduction

Use the pinned `requirements-modern-models.txt`, the local checkpoint, and a
locally built engine. Native weight rehydration and capture restoration are
explained in the native capsule. Original numerical sources remain reachable:

- `snapshot/convolution3d-runtime-2026-12-02`: `1e13f9db`.
- `snapshot/ltx-encoded-controls-2026-12-02`: `74b56a06`.
- `snapshot/ltx-encoded-audit-2026-12-02`: `0264a7e4`, original audit.
- `snapshot/ltx-encoded-audit-complete-sources-2026-12-02`: `ba7abe98`,
  explicitly fingerprints the transitive rational descriptor dependency. A
  complete fresh-restoration audit with this source list is also retained.

Restore the compact evidence:

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-02-ltx-encoded-convolution-controls \
    --restore results/ltx-encoded-restored
```

Independently regenerating all encoded weights currently uses a producer run
with `--save-operands`. It also recomputes products/outputs and can consume
several gigabytes of local storage; no weight or model download is implicit.
Here `results/native-restored` and `results/native-owned128` are the native
capsule restoration and checkpoint-rehydrated parent directories:

```sh
python scripts/ltx_convolution_controls.py \
    --capture results/native-restored/ltx-bitchecked-native128-20261202 \
    --parent results/native-owned128 \
    --capture-audit results/native-restored/checks/bitchecked-audit-128.json \
    --backend engine --device cuda --library /path/to/local/engine-library.so \
    --save-operands --output results/ltx-encoded-regenerated
python scripts/audit_ltx_convolution_controls.py \
    --campaign results/ltx-encoded-restored/ltx-encoded-controls-compact-20261202 \
    --capture results/native-restored/ltx-bitchecked-native128-20261202 \
    --parent results/native-owned128 \
    --weight-arrays results/ltx-encoded-regenerated \
    --output results/ltx-encoded-restored-audit
```

The auditor requires a clean committed source checkout. External encoded weights
must match the archived array identities exactly. It inherits the quantizer and
prepared operands; it separately replays integer dots, ordered FP32 scales/K
sums, zero flags, payload/issue counters, inverse descriptors, reference bounds
and output metrics. File/hash integrity checks are additional to these numerical
checks. Locally rebuilt library bytes can differ; no binary equivalence is
assumed without verification. No target latency, physical traffic, energy,
full-model quality or unseen-media validation is established here.
