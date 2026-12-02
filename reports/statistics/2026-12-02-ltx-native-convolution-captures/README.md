# Native LTX convolution captures

One cached LTX-Video0.9.7-dev checkpoint and one nine-frame media-test clip,
at128×128 and256×256. Each native decode records45Conv3d calls. These are
convolution-only mathematical work counts and sampled numerical evidence.

| Clip resolution | Encoded latent | Native convolution MACs | Sampled scalar outputs checked |
|---|---|---:|---:|
| 128×128 | 1×128×2×4×4 | 105,828,581,376 | 2,666,496 |
| 256×256 | 1×128×2×8×8 | 423,314,325,504 | 5,058,560 |

Use the `ltx-bitchecked-native{128,256}-20261202` records for current replay.
Their second native decode passes an explicit byte comparison, including zero
signs; each preserves all183arrays of its corresponding original capture.
Earlier `ltx-portable-native...` records are retained as historical validation
runs, not additional independent inputs. The two resolutions reuse one clip.

Source and original media/RGB identities, complete native outputs/latents,
per-call sampled inputs/outputs/positions, geometry, explicit tails, logs and
independent checks are preserved. Complete2×4×4regions account for83.5741% of
native convolution MACs, but only up to eight such regions/call are sampled.
That coverage fraction is not the fraction numerically checked or accelerated.
The decoder is noncausal; actual parent-prepared temporal context is retained.

The archive omits fixed weight arrays. `owned-parent/report.json` binds their
original identities, and the local pinned checkpoint can regenerate all45owned
NPZs exactly with `restore_ltx_capture_weights.py`. This was tested, including
whole-file hashes, baseline and original parent report. No model/media download
or model execution is performed during that reconstruction.

## Reproduction

Use the existing pinned `requirements-modern-models.txt`. The checkpoint root is
`Lightricks/LTX-Video-0.9.7-dev` revision
`2101082f5eb5540770a2df43747feadb6f69b889`; supply its local safetensors file.
Source commits are retained on immutable remote branches:

- `snapshot/ltx-native-capture-2026-12-02`: `c8a06459` historical portable capture.
- `snapshot/ltx-native-audit-2026-12-02`: `7c7cdfb7` historical independent audit.
- `snapshot/ltx-native-weight-restoration-2026-12-02`: `d1650aee` CPU rehydration.
- `snapshot/ltx-native-bytechecked-2026-12-02`: `7639ae40` byte-checked capture/audit.

From the experiments repository:

```sh
python scripts/archive_selective_reference_evidence.py \
    --output reports/statistics/2026-12-02-ltx-native-convolution-captures \
    --restore results/ltx-native-restored
python scripts/restore_ltx_capture_weights.py \
    --compact results/ltx-native-restored/ltx-portable-native128-20261202 \
    --parent-report results/ltx-native-restored/owned-parent/report.json \
    --checkpoint /path/to/snapshot/vae/diffusion_pytorch_model.safetensors \
    --output results/ltx-native-owned128
python scripts/audit_ltx_capture.py \
    --capture results/ltx-native-restored/ltx-bitchecked-native128-20261202 \
    --parent results/ltx-native-owned128 \
    --output results/ltx-native-restored-audit128
python scripts/audit_ltx_capture.py \
    --capture results/ltx-native-restored/ltx-bitchecked-native256-20261202 \
    --parent results/ltx-native-owned128 \
    --output results/ltx-native-restored-audit256
```

The native producer and its exact input conversion are documented in
[convolution-region-capture](../../../docs/convolution-region-capture.md).
Original reports/source snapshots in the capsule preserve historical identities;
current replay uses the byte-checked records. Archive verification checks file
integrity; the NumPy auditor separately checks geometry, ownership and local
convolution consistency against FP64 references with a conservative declared
rounding envelope. Preprocessing/native encode/decode remain inherited graphs;
the envelope does not certify vendor arithmetic bit for bit.

This capsule evaluates native execution. It does not evaluate optimized
Winograd/quantization execution, complete generation-task quality, physical
array scheduling or target energy. Changed resolution is not unseen-media
validation, and historical repeated captures do not increase sample diversity.
