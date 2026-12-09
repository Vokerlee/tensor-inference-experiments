# Late integer queries from packed BF16 activation windows

A fixed eleven-bit word window preserves a declared family of later integer
queries without preserving every original BF16 value. An indexed small-value
continuation extends that family to half-range clipping. The implementation
routes reads using the requested scale and the stored cell maximum.

On the existing SANA/LTX source samples, the base uses fewer logical bytes than
the tested lossless controls. Sidecars and indexes narrow this advantage; one
attention configuration loses storage efficiency. These results establish a
working reference representation and paid logical layout, not chip energy,
hardware throughput, model-quality improvement or a complete precision policy.

## Numerical contract

For source maximum magnitude word `uA`, the base stores the signed difference
from `max(uA - 1023, 0)` in eleven bits. Larger words recover exactly; smaller
values become zero. Those discarded values lie below `A / 254`, where `A` is
the original maximum. The base preserves ideal divided/RNE integer queries at
scales at least `A / 127`. It uses a two-byte maximum per cell.

Half-range INT8 clipping can require an erased small value. The continuation
retains the next 128 magnitude words, down to `max(uA - 1151, 0)`. For a cell
with `Z` zero base codes and `E` additional retained values, a nonempty sidecar
uses `ceil(Z / 8) + E` bytes: a bitmap over zero positions and one sign/position
byte per retained value. Empty sidecars use no payload.

The actual implementation uses explicit FP32 division, nearest-even integer
rounding and symmetric clamp. With `RN32` denoting FP32 rounding, it routes a
request by the two scale floors `RN32(A / 127)` and `RN32(RN32(A / 2) / 127)`.
Only cells needing nonempty continuations read their indexes and sidecar bytes.
A smaller scale is rejected. Supporting it requires a declared raw alternative
or producer recomputation; erased data cannot be recovered automatically.

This contract does not cover reciprocal/FTZ alternatives, raw BF16 consumers,
arbitrary moments, FP8 conversion or maxima of partial producer cells. Whole-cell
unions are supported. Encoding before another arithmetic transform, including a
Winograd transform, requires a different correctness argument. Simple im2col
gathering preserves values, but its quantizer groups must still meet the cell
alignment/scale contract.

## Controls and paid layout

The analytical lossless control chooses between raw cells, exponent-span coding
and exponent-dictionary coding. All modes pay two header bytes, including raw
escapes; dictionary entries also cost bytes. Its access indexes and encoder
work are omitted, making it an optimistic comparison. Standalone raw BF16 pays
no headers. These controls are not reproductions of existing GPU codecs or an
optimal compression frontier.

The continuation implementation actually stores dense uint16 cell offsets and
uint32 row bases. A row arena exceeding 65,535 bytes is rejected. A coarse read
uses the fixed base only. A fine read additionally pays its sidecar, two offset
bytes per active cell and one four-byte base per active row. Full and channel-tail
segments have their actual sizes; SANA's 2880 channels are not padded to a full
256-value tail cell for storage.

Known mechanisms are substantial comparators: [DFloat11](https://arxiv.org/html/2504.11651v3)
prepares lossless exponent codes and materializes BF16 weights, while
[ZipServ](https://doi.org/10.1145/3779212.3790250) fuses prepared exponent decoding
into matrix execution. Progressive coding, sparse escapes and exponent sharing
are established foundations. A numerical minifloat conversion and retaining an
interval of original words have different underflow semantics; see the
[Block Minifloat author chapter](https://phwl.org/assets/images/2021/10/sfox21.pdf),
Sections 5.2–5.3. None of these scope comparisons alone proves novelty.

## Frozen observations

The population contains 56 SANA FFN inputs and 12 LTX attention/FFN inputs,
with 34,037,760 saved source values. Groups of 32 and 256 reuse the same data.
There are 192 full/tail cases per experiment. No new model, weight loading,
neural evaluation, GPU execution or activation capture is performed.

All quantities below are logical bytes. The lossless column is the optimistic
control; fine-read bytes include the actual continuation indexes.

| Source | Cell | Raw | Lossless | Base | Indexed storage | Fine read |
|---|---:|---:|---:|---:|---:|---:|
| SANA FFN | 32 | 5,160,960 | 4,041,492 | 3,709,440 | 3,981,821 | 3,905,759 |
| SANA FFN | 256 | 5,160,960 | 3,974,936 | 3,569,664 | 3,753,031 | 3,752,163 |
| LTX attention | 32 | 12,582,912 | 9,322,832 | 9,043,968 | 9,509,011 | 9,176,657 |
| LTX attention | 256 | 12,582,912 | 9,479,891 | 8,699,904 | 8,838,872 | 8,830,308 |
| LTX FFN | 32 | 50,331,648 | 40,005,427 | 36,175,872 | 38,911,766 | 37,918,724 |
| LTX FFN | 256 | 50,331,648 | 40,301,511 | 34,799,616 | 37,842,025 | 37,829,635 |

Base savings against these controls are approximately 3–14%. Adding eight bytes
per cell for two FP32 moments removes the group-32 storage advantage in all
three source categories. The indexed continuation also loses storage efficiency
for LTX attention at group 32. Write cost, coarse/fine read mix and actual reuse
must be considered separately. Matrix output panels do not automatically imply
repeated source-memory reads when decoded arguments remain resident.

Half-range clipping exposes 64,543/115,343 base INT8 code differences for SANA
at groups 32/256; 35,251/59,059 for LTX attention; and 751,879/2,009,136 for LTX
FFN. Every extended code matches its original-source query. Corresponding INT4
queries already match with the base. These are forced diagnostic queries, not a
chosen clipping policy, measured failure prevalence or task-quality evaluation.

The actual serializer was checked on every source and case, including complete
decoded words, admitted code outputs, packed-field hashes and counted byte sizes.
A second execution adds a fixed checkerboard of half/full scale requests,
checks every routed code and read receipt, and preserves all previous numerical
fields. Eighteen focused tests include all finite BF16 words, every positive
finite maximum at query boundaries, the complete continuation-byte alphabet,
row tails, truncated payloads and index overflow.

## Physical and application limits

Alignment alternatives for 2/16/32/64/256-byte units are retained per case.
Independent 256-byte cell transactions erase the base-vs-raw read advantage
in these cases. Concatenation, staging and actual bank layouts are separate
implementation choices. Source maxima, comparisons, packing, prefix ranks,
variable appends, queues and backpressure also cost work. Adverse cells can
expand, and a complete raw-mode/overflow protocol is still required.

Preserving the same late quantizer avoids an additional numerical change only
within its declared interface. It does not show that exact late quantization is
better for a task than cheaper early INT8 or existing nine-bit POT-compatible
storage. That quality/cost comparison remains necessary before adopting this
representation. The route also does not select a network's precision or scale.

The fixed 256-byte matrix input and 128 FP32 outputs are not changed. Arbitrary
INT8 codes are not automatically native FP8 operands. No device energy or cycle
claim follows from the reference Python codec or the logical byte counts.

All statistics, source pins, original failed run, independent cost audit and full
serialization receipts are retained in the
[evidence capsule](statistics/2026-12-09-bf16-query-storage/README.md).
