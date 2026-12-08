# Ordered column retention without changing numerical results

The coherent complex F4 receiver now retains one transform column through all
K groups, inverses that column once and releases it before the next column.
This lowers live intermediate storage while preserving the previous packed
receiver's literal FP32 operation order and typed recurrence. Complete current
network outputs, layer trajectories and source headers match the earlier
control exactly. Under the declared common memory budgets, larger cohorts can
reduce weight programming. This is a stronger known-dataflow control, not a
new quantization method or a measured energy improvement.

## Arithmetic and lifetime

The consumer order is panel, column, K, canonical orbit, real product, row.
Columns are processed as0,1,2,paired3/4,5. K identifiers remain channel starts;
an explicit context permutation describes execution separately from canonical
source/panel coverage headers. All46 encoded source forms and scales remain
resident across columns and panels. All three native INT8 Karatsuba products
and their ordinary fixed128-FP32 returns remain paid. Proposed INT8K256/N128
arithmetic is distinct from the existing FP8 mode.

A self-conjugate column retains six real state planes; the complex column
retains twelve. Global conjugacy is respected: row4/column3 is the conjugate of
canonical row3/column4, not necessarily row3/column3. Each coordinate keeps the
same K update order, applies source then weight scales, adds in FP32 and rounds
to the same FP32/FP16/BF16 backing. The inverse executes only after all K groups
for that column. It is not repeated for each partial product.

The plane-at-a-time vertical transform preserves each output's first copy and
literal addition/subtraction sequence. The horizontal complex contribution is
added twice as two operations; it is not first doubled. Column5 stays last.
Bias is added once after all columns. The graph still uses140 additions,
40 assignments and one sign operation per region/output. No extra learned
matrix product, clipping, retry, calibration or wide fallback is introduced.

For R common4x4 output regions and N valid panel outputs, at most128:

| Owned array | Global packed control | Ordered column |
|---|---:|---:|
| FP32 / FP16 coordinate words | 144RN /72RN | 48RN /24RN |
| FP32 update/load scratch | 4RN | 4RN |
| Extra BF16 rounding scratch | 4RN | 4RN |
| Separate widened inverse column | 48RN | 0 |
| Live vertical inverse | 96RN | 32RN |
| Spatial result | 64RN | 64RN |
| Peak internal FP32 / FP16 / BF16 | 308RN /236RN /240RN | 148RN /124RN /128RN |

The global control releases its widened column before allocating the spatial
result; its peak is not the sum of every row in the table. The ordered control
has its spatial result live throughout and reuses update scratch for plane
loads. Weak-reference tests check that completed column arrays do not survive
into the next allocation. At R16/N128 the ordered FP16 core is253,952 bytes,
versus483,328 previously, a47.46% reduction in these named arrays.

Source transformations/codes, prepared weights, native dot/scale workspaces and
caller output are outside this core inventory. Total initialization still
writes all36 planes across successive lifetimes. Total coordinate reads,
writes, conversions and scalar inverse work are unchanged for each format.
A lower peak does not prove lower physical memory traffic or adequate ports.

## Numerical evidence

Independent INT64 four-dot reconstruction and recurrent Torch stores cover both
pair guards, multiple K blocks and N tails. Tests also cover all36 independent
real coordinate basis vectors, negative zero and nine recurrent random states
across FP32/FP16/BF16 and R1/17/53. Unsupported state/schedule declarations and
omitted initialization/conversion/return work are rejected.

All48 old frozen operators were replayed with global and ordered states in all
three formats. Complete output identities, metrics, regional SSE and canonical
source/panel headers match. The original four guard controls still reproduce
the earlier factorial evidence. Offline SHA fingerprints are proof instruments,
not hardware observers.

The same128px SANA decoder crop and24 ordinary3x3 layers were then executed with
the three ordered controls. Two native repetitions match the saved reference.
Each policy receives its own propagated inputs. Against the historical global
control in the same format, all final words,24 layer input/output trajectories,
591 complete current source/panel records and all non-peak work counters match.
PSNR is therefore unchanged:49.455706dB for FP32,49.516975dB for FP16 and
49.051666dB for BF16. Each issues656,880 array/return vectors.

A separate frozen retile gate cyclically repeats three captured layer shapes
from two captures to83 rows. Global packed FP16, quadratic FP16 and ordered
FP16 each compare unsplit output with cohorts7/16/79:54 code/scale/output checks
pass. Packed and ordered unsplit identities also match. These are geometry
checks using repeated patches, not independent samples or a new full-network
forward at larger cohorts. One cropped decoder does not establish semantic
quality, FID or population/task acceptance. The scoped regression passes1,209
tests with two existing warnings.

## Matched memory and execution-order comparison

The common contract retains all previous reservations: encoded source/scales/
support, source directory, weight slots, encoder/receiver workspace, caller
copy, fixed128-lane raw prefix, return queue, loaded-state registers and
packet descriptors. Conservative36-plane version tags remain charged even
though only twelve coordinate planes are simultaneously live. No prefix,
inverse or caller aliasing, spill or double-buffer overlap is credited.
Encoder262,144 bytes, receiver65,536 bytes and64-bit tags remain reservations,
not minimum RTL or a proof that global host-transformed arrays fit the arenas.

The experiment compares both executed layouts for all three formats, compact
and K-padded sources, cache slots1/4/16 and cold LRU/MRU/MIN controls. Independent
arithmetic verifies864 memory scenarios and2,592 cache-policy replays, including
maximal admission and the actual column-before-K permutation. Group identifiers
are not repurposed as column identifiers. MIN bounds equal-slot fills, not
unequal useful tail bytes.

At2MiB in each arena, padded sources and one cached context:

| Path | Padded PE program bytes | Useful backing-fetch bytes | Largest cohort R |
|---|---:|---:|---:|
| Global FP32 | 628,326,400 | 504,725,504 | 41 |
| Ordered FP32 | 380,796,928 | 302,415,872 | 70 |
| Global FP16 | 565,936,128 | 460,423,168 | 50 |
| Ordered FP16 | 360,677,376 | 291,340,288 | 79 |
| Global BF16 | 565,936,128 | 460,423,168 | 50 |
| Ordered BF16 | 370,737,152 | 296,878,080 | 77 |

Largest R is the maximum over layers; admission is layer-specific, including
ten early layers whose complete region coverage already fits. Ordered FP16
reduces these padded program bytes36.27% relative to its own global control.
The array/return work, scalar work and inherited R16 numerical result remain
unchanged. Larger-cohort capacity is conditional regrouping of audited current
codes; the retile gate above is narrower than a new complete network execution.

With16 cached contexts and MRU, ordered FP16 has445,218,816 padded program bytes
and335,511,552 useful fetch bytes, both worse than its one-slot result. Reserving
cache space reduces cohort size. A source-cache hit and keeping the active PE
weight context are different events. A sampled larger cache is not automatically
an improvement. The existing localF2 control has136,019,968 padded program bytes
in the one-slot contract, but892,928 array vectors: ordered F4 is still not an
unconditional winner. See the [earlier matched comparison](2026-12-08-typed-convolution-storage.md).

Spatial partials remain live across columns. Their logical graph edges include
56RN FP32 reads,72RN writes and16RN final reads. Across this scope that is
362,643,456 /466,255,872 /103,612,416 bytes. These edges must be assigned to actual
registers/SRAM/ports in a service model. The same horizontal graph can map to
different memories under full vertical retention; these numbers are neither
all additional SRAM traffic nor free processing. No physical energy, latency,
photonic speedup or achieved throughput follows from program-byte savings.

## Relation to established implementations

This control follows known separable/streamed transformation principles.
[Andri et al.](https://arxiv.org/html/2209.12982v1), IV-B1/B2, describe row/tap
transform engines, intermediate registers and memory-access constraints.
[NVDLA](https://nvdla.org/hw/v1/ias/unit_description.html#convolution-mac)
performs Winograd post-additions in its convolution pipeline. Neither a smaller
array allocation nor use of fixed additions establishes novelty by itself.
The present result supplies an executed, numerical-order-preserving baseline
and explicit memory/cache tradeoffs for subsequent comparisons.

## Reproduction and preserved evidence

[Lossless evidence and resource records](statistics/2026-12-08-ordered-column-state/README.md)
include full current/frozen headers, independent replay audits, capacity sweeps,
retile identities and hashes. The immutable source snapshot is
`snapshot/ordered-column-state-source-2026-12-08`; historical source commits are
also embedded in each report. All jobs use a3GiB hard memory limit,2.5GiB soft
limit, no swap, two CPUs and a live4GiB Windows-host free-space guard. All recorded
memory-limit/OOM events are zero. No new model, capture or output-array archive
was created. Host execution durations are not target-chip measurements.

Entry points are `probe_coherent46_receiver.py --ordered-columns`,
`probe_cpu_sana_axis_sharing.py --cases coherent46-ordered-fp16`,
`audit_ordered_column_replay.py`, `probe_ordered_column_storage.py`,
`audit_ordered_column_storage.py` and `probe_typed_retile.py --ordered-columns`.
Their `--help` options describe explicit input reports and bounded settings.
The earlier capsule supplies the historical packed baseline directly, without
restoring duplicate tensor files.
