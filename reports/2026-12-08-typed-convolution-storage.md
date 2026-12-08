# Typed state, common memory budgets and distinct weight-memory events

A complete conditional storage comparison now separates input matrix geometry
from intermediate result format. Current packed-complex and quadratic controls
are compared with the existing localF2 receiver under the same argument/result
budgets. The narrower state permits larger cohorts and fewer PE weight programs
in this contract, but localF2 still has substantially fewer weight programs
while executing more matrix vectors. No total-energy winner follows.

## Explicit scope and reservations

R denotes common4x4 output regions; N is a valid output-panel width, at most128.
Packed complex input still has46 real INT8 forms, quadratic input49, and localF2
four2x2 windows with16 forms each. Result precision does not alter those input
codes, K256/N128 product geometry or fixed128-FP32 returns. INT8K256 remains a
proposed numerical mode; it is not the existing FP8 arithmetic.

All encoded source codes, scales and support for a cohort remain resident across
N panels. A padded source reserves complete K256 blocks; the compact control
reserves only valid channels. A weight-cache slot reserves33,344 bytes:32,768
code bytes,512 scale bytes and64 descriptor bytes. Original inputs, prepared
weight backing and complete model/skip tensors are outside these two arenas.
Backing fetches and repeated programming of the active PE context are counted
as different edges.

The typed result inventory includes:

| Reservation | Packed complex | Quadratic column |
|---|---:|---:|
| Coordinate words, update scratch and BF16 rounding scratch | (36w+4+b)RN | (49w+4+b)RN |
| Peak column/vertical/spatial inverse workspace | 160RN | 176RN |
| Separate caller-panel copy | 64RN | 64RN |
| Fixed128-lane raw prefix | 2R×512 | R×512 |
| Version-tag reservation | aligned36R×8 | aligned49R×8 |
| Prefix-tag reservation | aligned2R×8 | alignedR×8 |

Here w is4 bytes for FP32 or2 for FP16/BF16; b is4 for the BF16 rounding
scratch and0 otherwise. Tags and descriptors use declared64-byte alignment.
An additional64R region-metadata reservation,65,536 receiver-workspace bytes,
eight512-byte return packets, eight512-byte loaded-state registers and eight
64-byte descriptors remain charged. The localF2 control retains its existing
six-plane/four-window state, row scratch and richer role metadata, plus the same
additional in-flight state/descriptor reservations; it does not gain an
unimplemented16-bit feedback path.

Encoder workspace262,144 bytes, receiver workspace and64-bit tags are explicit
reservations, not measured minimum RTL requirements. Encoded-source residency
assumes a blocked producer; the current CPU receiver can materialize larger
transformed-source arrays. This table does not claim that all current host
arrays fit these arenas, or establish source-transform rate, physical bank
ports, allocation aliasing or overlap with vector/skip users. No alias between
raw prefix, inverse and caller allocations is credited.

## Complete current-context comparison

Seven numerical policies reuse their own earlier current headers from the same
128px decoder, central4x4 latent crop and24 ordinary3x3 layers. Three state formats
for packed complex, three for the quadratic column inverse and the localF2
reference are compared. Quality belongs to those existing R16 forwards; neither
larger-cohort network execution nor population/task acceptance is inferred.

The sweep covers1/2/4MiB per arena, compact/padded source layouts, sampled weight
cache sizes and cold LRU/MRU/MIN controls:4,834 scenarios. Independent arithmetic
reconstructs every byte reservation, verifies the next cohort would not fit,
and replays cache misses and PE programming separately.

At2MiB per arena with padded sources and one cached weight context:

| Policy | Padded PE program bytes | Useful backing-fetch bytes | Largest cohort R | Recorded array vectors |
|---|---:|---:|---:|---:|
| Packed complex FP32 | 628,326,400 | 504,725,504 | 41 | 656,880 |
| Packed complex FP16 | 565,936,128 | 460,423,168 | 50 | 656,880 |
| Packed complex BF16 | 565,936,128 | 460,423,168 | 50 | 656,880 |
| Quadratic FP32 / column | 713,359,360 | 557,613,056 | 35 | 676,104 |
| Quadratic FP16 / column | 595,099,648 | 473,071,616 | 45 | 676,104 |
| Quadratic BF16 / column | 605,552,640 | 478,707,712 | 44 | 676,104 |
| LocalF2, finer prepared-weight grid | 136,019,968 | 115,048,448 | 96 | 892,928 |

Packed FP16 reduces padded PE programming9.93% relative to packed FP32 here,
with unchanged array/return work. Its inherited image PSNR is49.5170dB versus
49.4557dB for packed FP32 on this crop; this does not establish a general
precision/accuracy ordering. Quadratic FP16 has49.6645dB and localF2 50.3047dB.
Other byte budgets and source layouts are preserved in the capsule rather than
collapsed into a universal ranking.

LocalF2 requires about4.16 times fewer padded PE program bytes than packed FP16,
while issuing more array vectors. Weight setup, source/state/return movement,
postprocessing and array costs therefore all matter. These are logical bytes
and conditional events, not measured program latency, SRAM/NoC energy or a
photonic speedup.

## A cache hit does not eliminate PE programming

The active PE retains one weight context. A different ARG-cache hit can avoid a
backing fetch while still requiring that context to be programmed into the PE.
For localF2, the sampled up-to16-slot MRU control reduces useful backing fetches
from115,048,448 to88,768,512 bytes but increases padded PE programming from
136,019,968 to154,992,640 bytes. Its maximum cohort falls96->77 because cached
weights compete with source storage. Lower cache-miss traffic alone is not a
complete optimization objective.

MIN knows the future and bounds equal-size misses/padded fills, not unequal
useful-tail bytes. The separately reported sampled offline choice minimizes
padded fills among the sampled slot sizes; it is not a deployable live policy
or a globally optimal joint dataflow.

## Code, scale and output identity across cohort sizes

Optional per-row identities verify codes and source scales without saving their
arrays. Three selected layer shapes across two old captures are expanded to53
rows by cyclically repeating captured patches. This exercises cohort geometry,
not new independent media. Packed FP16 and quadratic FP16 compare unsplit53-row
execution with7-,16- and50-row chunks: all36 comparisons preserve every row's
code/scale identity, complete output words, matrix products and fixed returns.
Prepared weights stay unchanged; program bytes vary with regrouping.

These six frozen operators provide an empirical retile check, not a proof for
every tensor, format or whole decoder at arbitrary cohorts. The localF2 R96
capacity result remains a fixed-code counterfactual. SHA diagnostics are offline
verification, not lightweight statistics computed by target hardware.

## Prior work, evidence and reproduction

[HBQ](https://arxiv.org/html/2609.00450v1) already connects compressed partial sums
with buffer capacity and reloads. [APSQ](https://arxiv.org/html/2505.03748v1)
already combines accumulation quantization, grouping and hardware. Fixed narrow
state or a tiling benefit alone is not a new contribution. The present comparison
supplies stronger quantitative controls for a specified future mechanism.

[The lossless capsule](statistics/2026-12-08-typed-convolution-storage) preserves
the entire sweep, independent audits/summaries, all retile checks and host
resources. The1,154-test scoped regression passes with two existing dependency
warnings. Jobs use3GiB maximum,2.5GiB memory-high, no swap, two CPUs and a live
host-space guard; recorded limit events are zero. No model or output tensor
archive is added.

`typed_convolution_storage.py` keeps typed result/storage separate from the
existing input geometry. `convolution_context_headers.py` selects matching
independent audits for current cases. `probe_typed_convolution_storage.py`
reads three existing capsules and sweeps budgets; `audit_typed_convolution_storage.py`
reconstructs memory and cache/PE events without importing the typed planner.
`probe_typed_retile.py` uses old captures and optional row diagnostics to check
fixed-operator regrouping. The byte sweep reads only statistical capsules; the frozen numerical check
requires the existing local checkpoints and captured operands.
