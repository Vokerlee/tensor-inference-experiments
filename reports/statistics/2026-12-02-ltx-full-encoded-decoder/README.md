# Complete LTX decoder: fixed encoded convolution controls

One nine-frame media-test clip, encoded once by native LTX-Video 0.9.7-dev,
revision `2101082f5eb5540770a2df43747feadb6f69b889`, then decoded from exactly
its captured latent. Each run executes all 45 eligible inner Conv3d calls.
Both original decoder outputs reproduce their native captures byte for byte.
The two resolutions reuse one clip and are not independent validation media.

## Results

Native-reference PSNR measures numerical fidelity to the unmodified decoder.
Source-RGB PSNR measures reconstruction against resized input frames; the audit
normalizes their uint8 values by 255 in FP64. These are different comparisons.
Neither evaluates representative text/video generation or perceptual quality.

| Resolution | Path | Dense N128 partial vectors | Native-reference PSNR, dB | Source-RGB PSNR, dB |
|---|---|---:|---:|---:|
| 128×128 | Native | — | Identical | 26.940547 |
| 128×128 | Spatial SFC46 | 1,202,624 | 44.350389 | 26.898462 |
| 256×256 | Native | — | Identical | 31.175954 |
| 256×256 | Spatial SFC46 | 4,810,496 | 47.480708 | 31.062539 |
| 256×256 | Hybrid only for C256 | 4,480,768 | 47.189458 | 31.065478 |

The hybrid replaces 11 of 45 convolutions, reducing total receiving vectors by
6.8543% against the spatial control, including actual odd temporal tails. Its
native-reference PSNR is lower by 0.29125 dB. The two quantized source-RGB scores
are close; their 0.00294 dB difference is not an established quality improvement.
Total prepared code inventory increases from 2,714,320,896 to 2,883,141,632 bytes
(+6.2196%), including spatial tail representations. These inventories are
materialized numerical arrays, not target traffic, compulsory cold reads or
simultaneous target residency. Native receiving-vector counts are absent
because its implementation uses a different arithmetic/dataflow.

All paths use current transformed-activation ranges, symmetric INT8 codes,
FP32 scales, proposed K256/N128 grouping and FP32 inverses. Fixed transformed
weights are prepared once per layer/context. Spatial tails are padded/cropped
with their extra work charged. Odd temporal outputs use a real single-frame
spatial path, with no synthesized future frame or discarded output pair.
Parent padding/context handling remains intact. These are fixed shape-only
controls, not an adaptive quality/energy algorithm or a new filtering identity.

## Error interpretation and retained evidence

The NumPy audits retain per-frame source-RGB scores and the exact output-error
identity: total reconstruction SSE equals native reconstruction SSE plus
squared implementation difference plus twice their error inner product.
At 256×256 those terms are:

| Path | Native reconstruction SSE | Squared implementation difference | Twice error inner product | Total reconstruction SSE |
|---|---:|---:|---:|---:|
| Spatial SFC46 | 1349.734352 | 31.606247 | 4.106025 | 1385.446624 |
| C256 hybrid | 1349.734352 | 33.798534 | 0.976553 | 1384.509440 |

The larger implementation discrepancy therefore does not imply a larger source
reconstruction error in this particular comparison. This identity is neither a
causal error attribution nor evidence of linear propagation through the network.
At 128×128 the cross term is negative and partially offsets the added squared
difference; all corresponding values are retained rather than assumed away.

The capsule preserves five full raw outputs and BF16-arithmetic images, all 225
call records, source/environment identities, prepared weight identities, actual
work/memory records, installed LTX source and logs. Independent checks cover
6,193,152 raw output values, image arithmetic/metrics, exact geometry/tail/dense
issue counts and 292 prepared code/scale identities against the separately
[replayed local controls](../2026-12-02-ltx-encoded-convolution-controls).
Both complete audits pass again after fresh restoration of all three capsules.

Whole-network arithmetic and actual conditional zero flags are inherited;
the postprocessing auditor does not independently execute the neural network.
Conditional zero counts are checked against the independent dense bound.
The earlier local controls independently replay integer dots/inverses, with
explicitly stated scopes. CUDA allocation, patch batching and materialized
products do not establish target SRAM liveness, timing, physical transfers or
energy. This decoder-only study does not establish a whole-generator gain.

## Reproduction

Use the existing pinned `requirements-modern-models.txt`, the local checkpoint
and strict engine at `8fbecbeac946c262f0303931fe53df7490d1ae18`. Original binary
SHA256 is `8aead96d8971cf451966408a59cae6214aefac6564060fa5006d4988c1bb838a`.
Original sources are reachable on immutable remote branches:

- `snapshot/ltx-full-encoded-decoder-2026-12-02`: `7c1464a3`.
- `snapshot/ltx-full-encoded-audit-2026-12-02`: `173135a1`.

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-02-ltx-full-encoded-decoder \
    --restore results/full-decoder-restored
```

Restore the [native input capsule](../2026-12-02-ltx-native-convolution-captures)
and its checkpoint-rehydrated parent, and the local encoded control capsule,
using their documented recipes. No checkpoint is included or downloaded.
With those restored paths:

```sh
python scripts/audit_ltx_encoded_decoder.py \
    --campaign results/full-decoder-restored/ltx-encoded-full256-20261202 \
    --capture results/native-restored/ltx-bitchecked-native256-20261202 \
    --parent results/native-owned128 \
    --encoded-controls results/encoded-restored/ltx-encoded-controls-compact-20261202 \
    --encoded-audit results/encoded-restored/ltx-encoded-controls-compact-audit-20261202/report.json \
    --output results/full-decoder-restored-audit256
```

The producer and its original-first checks are described in
[full decoder execution](../../../docs/ltx-full-decoder.md). The 128px run uses
`--cases original spatial-sfc46`; the 256px run uses all three cases. Both use
`--tile-batch 64`. Audit/replay source checkouts must be clean and committed.
Archive integrity and committed source identities are separate checks from
numerical validity. Rebuilt engine bytes are not assumed identical; its
integer-valued BF16 products serve as bounded INT8 numerical oracles.
