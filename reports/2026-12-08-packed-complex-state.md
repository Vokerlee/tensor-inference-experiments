# Conjugate-packed Winograd state with typed retention and a real-only inverse

The existing complex F4 receiver now has a stronger storage control: retain36
real values, use actual FP32/FP16/BF16 backing, and perform the separable inverse
with real additions. This combines known conjugate packing with the previously
validated rounded-state mechanism. It reduces owned internal workspace relative
to the quadratic49 control, with a small quality tradeoff on the existing complete
cropped decoder. It does not establish a new quantization algorithm or an energy
saving.

## Arithmetic and explicit arrays

Complex F4 has16 self-conjugate coordinates and10 non-real conjugate pairs.
One real value per self-conjugate orbit and two per complex pair require36 real
state planes. The encoded operands still have46 real product forms: every complex
pair uses all three Karatsuba products and all three fixed FP32 array returns.
Packing post-product state does not remove operand forms or matrix operations.

Each K256 contribution is reconstructed in integer arithmetic before applying
its current source scale followed by its prepared weight scale in FP32. Real
and imaginary state components are updated separately in FP32 and rounded to the
selected backing format. Known imaginary zeros of real orbits are omitted.
No activation calibration, extra policy GEMM, clipping, retry or wide fallback
is introduced. Both source and weight pair guards remain independently defined;
these packed controls use the previously measured sum-aware pair guards.

Conjugacy is global: coordinate(i,j) pairs with(conj(i),conj(j)). In particular,
the fourth and fifth rows of a complex column need not be conjugates. The inverse
loads a real self-conjugate column or a complete complex column, retains24 real
vertical values, then produces16 real spatial values. It synthesizes the paired
column algebraically. All36 stored planes are read exactly once for the inverse.
The implemented fixed graph uses140 additions,40 copies and one sign operation
per region/output. Doubling uses repeated additions; no unimplemented common
subexpression or fused return is credited.

For R common4x4 output regions and N valid panel outputs, the named arrays are:

| Array | Bytes |
|---|---:|
| Packed coordinate words, FP32 / FP16 | 144RN / 72RN |
| FP32 update scratch | 4RN |
| Additional BF16 rounding scratch | 4RN |
| Largest widened column | 48RN |
| Retained vertical inverse | 96RN |
| Spatial result, allocated after releasing the column | 64RN |

Peak owned coordinate/update/inverse arrays are308RN bytes for FP32,236RN for
FP16 and240RN for BF16. At R16/N128 these are630,784 /483,328 /491,520 bytes.
The existing quadratic49 FP16/column path uses569,344 bytes: packed FP16 is15.11%
smaller. FP16 reduces the packed FP32 inventory23.38%. These are named-array
inventories, excluding caller output, source/W encoding and native-dot/scale
workspaces; they are not whole-process RSS, physical SRAM allocation or a bank
schedule. No execution with a larger cohort is credited yet.

## Independent numerical checks

All36 independent real basis vectors match a separately expanded complex128
inverse exactly. Tests explicitly include a complex column whose row pair is
not conjugate. Independent INT64 four-dot complex products and Torch recurrent
stores check FP32, FP16 and BF16 across both pair guards, multiple K blocks and
N tails. Floating inverse comparisons use a magnitude-based rounding bound.
The real-only inverse is algebraically equivalent, but does not promise the
same FP32 association as the original library inverse.

All48 old frozen operators were replayed with the original four guard controls
and three packed state formats. Original controls reproduce the earlier output
words, metrics, regional SSE and matrix work exactly. At the best original pair
policy, aggregate reference SSE is45,603,939.489 for full-complex FP32,
45,603,939.505 for packed FP32,45,602,317.395 for packed FP16 and46,005,204.489
for packed BF16. All use169,440 array/return vectors on this frozen scope.

The complete128px decoder uses the old central4x4 latent crop and all24 selected
ordinary3x3 layers:99.9014% of recorded dense3x3 MACs only. Two native repeats
match the saved reference. Every modified policy receives its own current
propagated inputs; no original activation tensors replace altered inputs.

| Path | Image PSNR, dB | Maximum raw error | Array / return vectors |
|---|---:|---:|---:|
| Full-complex FP32, original inverse | 49.5461 | 0.068359375 | 656,880 |
| Packed FP32, real-only inverse | 49.4557 | 0.068359375 | 656,880 |
| Packed FP16, real-only inverse | 49.5170 | 0.076171875 | 656,880 |
| Packed BF16, real-only inverse | 49.0517 | 0.0859375 | 656,880 |
| Quadratic49 FP16 / column | 49.6645 | 0.06640625 | 676,104 |
| Local F2, finer prepared-weight grid | 50.3047 | 0.087890625 | 892,928 |

Packed FP16 is0.0292dB below the original complex result and0.1475dB below the
quadratic49 FP16 result here. BF16 is less accurate in this run. The packed
FP32 inverse's extremely small frozen aggregate-SSE difference does not imply
identical complete-network outputs: layer-boundary rounding changes subsequent
inputs. FP16's improvement over packed FP32 on this crop is not a general
accuracy guarantee. Final words, all layer trajectories and complete current
headers differ from the original complex path; those differences are preserved.

Original complex, quadratic49 FP16 and local-F2 controls reproduce historical
final identities, quality, tails and complete layer records exactly. One cropped
reconstruction does not establish FID, task acceptance or population quality.

## Placement and service remain decisive

For packed FP32/FP16, initial zero-state writes cost233,127,936 /116,563,968 bytes;
recurrent reads plus writes cost794,935,296 /397,467,648 bytes. The fixed FP32
raw returns remain336,322,560 bytes. No zero-pruned state update or first-K
initialization bypass is credited.

| Selected placement | Packed FP32 bytes | Packed FP16 bytes |
|---|---:|---:|
| Inline codec; raw return bypasses SRAM | 1,028,063,232 | 514,031,616 |
| Raw FP32 written/read before update | 1,700,708,352 | 1,186,676,736 |
| Additional updated FP32 state written/read before codec | 1,700,708,352 | 1,748,484,096 |

The late-codec placement reverses the selected traffic benefit, increasing bytes
2.81% relative to packed FP32. These are selected coordinate/raw interfaces;
inverse/spatial, source/W, metadata, physical packing and ports are additional.
The FP16 path still requires198,733,824 scalar conversions,140,451,840 scale
multiplications and70,225,920 state additions over the modified layers. These
need vector-unit/converter service even when array MAC work is much larger.
No target throughput or total-energy conclusion follows from byte or MAC ratios.
At the executed common R16, packing changes no weight-program events.

## Prior work and reproduction

Conjugate packing and46 real products are explicit in
[Wino Vidi Vici and its supplement](https://iris.polito.it/retrieve/handle/11583/2987510/702514).
Compressed recurrent state and tiling/reload effects are already established in
[HBQ](https://arxiv.org/html/2609.00450v1) and
[APSQ](https://arxiv.org/html/2505.03748v1). The present combination is a stronger
working comparator, not evidence that these known mechanisms become novel when
combined by name. Comparisons must retain source coding, numerical quality,
state lifetime, converter service and context costs together.

[The lossless capsule](statistics/2026-12-08-packed-complex-state) contains frozen
and complete results/headers, independent audits, the initialization-inclusive
placement ledger and host-resource evidence. No model or output tensor archives
are added. The1,067-test scoped regression passes with two existing dependency
warnings. Jobs use3GiB maximum,2.5GiB memory-high, no swap, two CPUs and a live
host-space guard. The complete run reaches the soft memory-high threshold
(peak2,686,214,144 bytes;1,575 high events), with no hard-limit or OOM event.
This resource result must not be described as zero memory-pressure events.

The default receiver remains unchanged. `coherent46_receiver.replay` accepts
`inverse_layout="packed-column"` with `state_format="fp32"`, `"fp16"` or `"bf16"`.
`packed_complex_inverse.py` defines known orbit storage and the real add graph.
`probe_coherent46_receiver.py --packed-states` replays frozen controls. The
complete driver accepts `coherent46-packed-{fp32,fp16,bf16}`; independent
`audit_coherent46_headers.py` verifies all products, typed traffic, conversions
and inverse arrays. `profile_packed_complex_state.py` separates codec placements
and checks historical complete controls without restoring large report copies.
Existing pinned checkpoints and old captured inputs remain prerequisites.
