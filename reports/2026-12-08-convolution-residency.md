# Convolution retention: separate PE programming from backing fetches

A common conditional ARG/result memory model now compares current INT8 F2,
quadratic49, coherent complex46 and BF16 F4 contexts. More operand caching can
reduce backing reads while increasing matrix-array programming, because the
cache consumes space that otherwise retains activation rows. These events must
be priced separately before choosing a precision or convolution path.

This is a fixed-code regrouping analysis of existing numerical evidence. No
model is re-executed, and no new chip-energy or numerical-quality measurement
is inferred. Generic retention/cache exploration is established by
[LoopTree](https://doi.org/10.1109/TCASAI.2024.3461716) and related mapping tools;
[QUINN](https://doi.org/10.3390/computers15100667) provides another explicit
operator/dataflow traffic comparator. The present analysis is a comparison
component rather than a claim of a new replacement or scheduling algorithm.

## Matched inputs and explicit reservations

The two input capsules share the same cropped latent, CPU reference, native
repeats and24-layer scope. Current code/zero-support records come from each
policy's own propagated inputs. Independent numerical/header audits precede
normalization. At the original cohort of16 regions, every layer's array count,
valid MAC count and useful programmed-weight bytes reproduce its earlier audit.
Compressed reports and headers are read directly, without restoring raw copies.

All coordinates for a cohort remain encoded across N panels. Each N128 panel
finishes its K accumulation and inverse before releasing its result arena.
The PE holds one active weight context, whereas the ARG arena holds a configurable
cache of equal-size padded weight slots. Reusing an ARG slot avoids a backing
fetch but still programs the PE whenever its active context changes. Only an
identical consecutive PE context can avoid that programming event.

The declared reservations include:

- Source codes, scales, support flags and row directory, with compact-valid and
  padded-K layouts as separate alternatives.
- Padded weight cache slots, scale metadata and descriptors; quantized slots
  occupy33,344 bytes, BF16 slots32,832 bytes.
- Main state, inverse intermediate, an FP32 output copy and raw-product prefixes.
- F2 routing/scale metadata and row scratch, additional receiver/encoder workspace,
  and eight fixed512-byte return queue entries.

The workspace choices are explicit assumptions:256KiB encoder and64KiB receiver.
Their byte sums are checked, but their sufficiency for an actual implementation,
bank ports, overlap and clock timing are not established. Prepared backing banks
are outside ARG/result; their location and capacity are unspecified. Original
input/output storage, vector/skip users, preparation and physical transactions
are additional. Full complex state is charged; known conjugate-packed storage
is a required alternative, not a free discount.

INT8 K256 is a proposed mode; BF16 uses K128. Both retain256-byte argument and
128-FP32 fixed-return capacities. The earlier local F2 aggregate is itself a
proposed pre-return modification; it is not assumed to be available on every
matrix accelerator.

## Results under one hypothetical 2MiB/2MiB contract

The sweep covers2,718 reservations across1/2/4MiB capacities, both source layouts,
sampled cache sizes, and LRU/MRU/offline-MIN replacement. Each modeled cohort is
maximal for its selected reservation. This does not make the sampled cache-size
or loop-order search globally optimal.

The table uses padded source storage. Values are useful code bytes, excluding
scale/descriptor traffic, rounded to decimal MB for readability. Full integers,
padded PE bytes and metadata counters are preserved in the capsule.

| Numerical path | One-slot PE program, MB | One-slot backing read, MB | Cache up to16 + MRU PE program, MB | Cache up to16 + MRU backing read, MB |
|---|---:|---:|---:|---:|
| Complex46 INT8 | 806.715 | 806.715 | 806.715 | 670.073 |
| Quadratic49 INT8 | 557.613 | 557.613 | 557.613 | 469.107 |
| Local F2 INT8 | 115.048 | 115.048 | 129.303 | 88.769 |
| Classic F4 BF16 | 795.673 | 795.673 | 802.226 | 689.996 |

For F2, the sampled16-slot MRU alternative reduces useful backing code reads
22.84% relative to one slot, but increases padded PE programming13.95%. Its
largest cohort shrinks from96 to77 common regions. The byte counts at these two
interfaces therefore support different choices; the result cannot be called a
whole-energy improvement without the missing physical costs.

MIN supplies an offline future-aware bound, not a runtime activation policy.
Its guarantee concerns miss count and equal-size padded slot fills; it does
not solve a weighted replacement problem for unequal useful tail payloads.
Even selecting sampled cache sizes to minimize its backing reads can greatly
increase programming: for F2, useful program bytes rise to435.618MB while
backing reads fall to75.399MB. Padded PE programming grows3.39x versus one slot.
For BF16 F4 this backing-minimizing choice programs2.432GB of useful codes.
A minimum-fetch objective alone can thus favor an expensive matrix-context path.

All configurations retain the same recorded array work and inherited quality.
For context, the earlier full-crop PSNR values are49.5461dB for coherent46,
49.6809 for quadratic49,50.3047 for local F2 and50.8544 for BF16 F4. They are
properties of the earlier uniform numerical policies, not newly executed
regrouped or per-layer hybrid networks. Task quality is not additive over layers.
CPU analysis duration is not matrix-hardware time.

## Coverage and limits

F2 stores windows in offset-major order: all common regions for one subwindow
precede all regions for the next subwindow. Normalization uses `row % R`, not
`row // 4`. A preliminary private regrouping used the latter; correcting it
leaves that particular dataset's aggregate envelope counts unchanged. A targeted
fixture with asymmetric window support detects the distinction. The correction
is necessary for other inputs and does not change the existing numerical outputs.

Tests independently replay sparse PE/cache sequences, distinguish ARG hits from
PE-context persistence, account all three complex products, retain zero-work
storage, reject ambiguous contexts and enumerate capacity maximality. Existing
replacement traces are checked by an independent physical-slot replay. The
scoped regression passes974 tests with two existing dependency warnings.

The relevant next comparison is a fully specified retained-state/dataflow variant
against these strong controls. Source precision alone may not enlarge a cohort
when the result arena binds first; conversely, more result capacity may not help
an argument-limited path. This observation does not establish a new adaptive
controller, an energy model or a physical schedule.

## Reproduction and evidence

[Three lossless statistical payloads](statistics/2026-12-08-convolution-residency)
retain every scenario, summary and public analysis/test resource record. The
input [coherent](statistics/2026-12-08-coherent46) and
[quadratic](statistics/2026-12-08-quadratic-f4) numerical/header capsules are
reused, not duplicated. No models, activation captures or output arrays are added.
Analysis/test jobs use3GiB maximum,2.5GiB memory-high, no swap, two CPUs and a live
host-space guard; all recorded memory-limit events are zero.

`probe_convolution_residency.py` accepts the two compressed full-campaign reports
through `--integer` and `--bf16`, plus optional `--budgets`. The supplied archives
contain `coherent46-full24-20261208/report.json.gz` and
`quadratic-f4-full24-20261208/report.json.gz`, with adjacent compressed headers.
`analyze_convolution_residency.py` summarizes the resulting `--source` report.
`convolution_residency.py` and `convolution_context_headers.py` provide the
reusable conditional contract and audited context normalization.
