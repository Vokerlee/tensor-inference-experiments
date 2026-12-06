# Sparse extension applicability differs sharply between LTX projection roles

On existing LTX denoiser sources, a global degree-eight refinement rule selects
fine A9 for 89.77% of FFN groups but only 7.78% of self-attention-output groups.
The same rule selects 48.60%/50.01% of active SANA post-F2 groups. This is a
useful portability limit: a threshold that appears favorable in one source
location cannot be assigned the same work/quality tradeoff in another.

The experiment actually serializes and checks both S8 and full-A9 packets.
It also measures five established source quantizers. It neither runs receiving
matrix products nor evaluates a changed network, video quality or energy.

## Fixed sources and explicit numeric controls

SANA contributes the same 48 sampled convolution operators from two development
inputs, after the existing FP32 F2 transform. Four historical code/scale
identities match exactly. LTX contributes 288 native denoiser projection calls
from an existing 50-step, nine-frame, 256×256 trajectory: four sampled rows per
call at steps 0, 24 and 49. These are sampled rows, not full-call traffic or
consecutive-step prediction data. All source containers are hash checked.

K groups contain at most 256 source values. Symmetric A8 and A9 use containing
current FP32 scales; S8 chooses A9 only when its balanced HIGH has 1–8 nonzeros,
otherwise A8. Zero-point8 observes a current range containing zero. E4M3 uses
the existing containing power-of-two block scale and nearest representable
values. It is a POT source baseline, not every possible FP8 scale or receiving
implementation. No activation calibration or fitted layer precision is used.

The source errors below compare ideal decoded values with the saved FP32 source
and pool squared source errors/reference energies within each cohort. They do
not include receiving weights, inverse-transform amplification, cancellation,
residual gates or task metrics. SANA transformed coefficients and LTX raw
projection inputs are different observation locations.

| Source cohort | A8 L2 | A9 L2 | S8 L2 | Zero-point8 L2 | POT E4M3 L2 |
|---|---:|---:|---:|---:|---:|
| SANA post-F2, input 0 | 0.010868 | 0.005384 | 0.005722 | 0.008401 | 0.024619 |
| SANA post-F2, input 1 | 0.010824 | 0.005433 | 0.006081 | 0.008681 | 0.026590 |
| LTX self-attention output projection | 0.008384 | 0.004177 | 0.007614 | 0.007469 | 0.026685 |
| LTX last FFN projection | 0.017187 | 0.008849 | 0.009257 | 0.009639 | 0.026894 |

In the sampled attention cohort, zero-point8 has slightly smaller aggregate
source error than S8. In FFN, S8 remains close to full A9. Neither observation
determines receiving output or full-generator quality. In particular, comparing
these source errors cannot establish native INT9 versus native FP8×FP8 energy
or accuracy, because weight formats and arithmetic would also differ.

## Actual full-A9 index/bitmap packets

The bounded [-255, 255] code uses a signed LOW byte plus an overflow flag whose
polarity follows LOW. An FP32 scale and one marker byte precede either sorted
U8 indices or a bitmap. Counts 0–31 identify lists; marker 32 identifies a
little-bit-order bitmap. The encoder chooses the shorter body, with indices
preferred at ties when representable. Bitmap tail bits and noncanonical modes
are checked. This is established index/bitmap coding, not a new codec principle.

The full-A9 header occupies `5 + min(degree, ceil(K/8))` bytes; S8 instead uses
`5 + selected_degree`, at most 13 bytes. Every header is actually serialized
and decoded back to the original code and exact step. The statistics preserve
the headers, degrees, selected modes, per-cell errors and LOW hashes, without
duplicating the LOW operands or full source tensors.

| Cohort | Full-A9 header bytes | S8 header bytes | Shared LOW bytes |
|---|---:|---:|---:|
| SANA input 0 | 621019 | 266533 | 8945664 |
| SANA input 1 | 609039 | 268412 | 8945664 |
| LTX attention | 261157 | 49474 | 2359296 |
| LTX FFN | 347498 | 299225 | 9437184 |

Thus full-A9 metadata is about 11.07% of LOW bytes in attention but 3.68% in
FFN. The metadata quantity and selected fraction also change with denoising
step: FFN fine selection is 94.90%, 88.26% and 86.14% at steps 0, 24 and 49;
attention selection is 6.58%, 10.32% and 6.45%. The three sampled steps do not
support a causal next-step range predictor.

## A simpler full-A9 baseline must price both encoder and receiver work

Full A9 uses one source encoding trial. A projected lazy S8 frontend also
encodes rejected fine rows again as coarse. The following visits exclude early
zero rows, while still requiring range observation. The reference actually
materializes every quantizer; these are prospective encoding-work counts.

| Cohort | Full-A9 active encoding visits | S8 visits including failed trials |
|---|---:|---:|
| SANA input 0 | 7454720 | 11427872 |
| SANA input 1 | 7454720 | 11316096 |
| LTX attention | 2359296 | 4535040 |
| LTX FFN | 9437184 | 10403072 |

Fewer encoding visits alone do not establish an efficient policy. Full-A9
overflow entries number 241352 in attention and 165122 in FFN; S8 retains
3394 and 114905 respectively. All captured LTX receiving widths are 4096.
If each overflow triggers a resident-weight correction for every output,
the sampled sources imply up to 988577792/676339712 full-A9 product corrections
versus 13901824/470650880 for S8, attention/FFN. These are conditional work
opportunities before zero-weight/output gating, not measured circuit activity.
They show why source encoding savings cannot be evaluated independently of
receiving fanout.

A gated native9 core can use exactly the same compressed input packets, so the
packet does not distinguish it from the proposed upper-byte repair. Physical
side ports, inter-row packing, flag expansion, PE area/timing, prepared weights,
result traffic and whole-network quality remain open controls. Metadata can
reuse known argument padding on short K rows when the complete frame fits;
compact native9 is also a required short-row comparator. At full K256, inline
headers can cross a transaction boundary even for ordinary dynamically scaled
A8; common scale delivery must be separated from additional overflow metadata.

## Independent reconstruction and reproduction

The independent auditor imports neither the new observer nor either packet
implementation. It parses header bytes separately, recomputes zero-point8 row
by row and reconstructs source errors, identities and declared counts. Existing
symmetric/FP8 numeric definitions and the FP32 F2 transform remain shared and
are identified. It checks all 336 entries, 29,687,808 source values and 2,722,357
header bytes. All 90 affected tests pass.

The [capsule](statistics/2026-12-06-cross-model-source-extension/index.json)
preserves both full reports, all 336 compact numerical containers, aggregate
tables, logs and reproduction commands. Captures and checkpoints are not copied.
Use `probe_source_extension_statistics.py` and
`audit_source_extension_statistics.py` with the bound restored parent captures.
The result supports role-specific feasibility tests and stronger full-A9/FP8
controls, while leaving algorithm novelty and end-to-end benefit unresolved.
