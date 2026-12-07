# Current-source preparation preserves bits and trades cache capacity for work

Direct current-row and current-column affine8 source providers now execute
inside both matched F2 inverse schedules. Across twelve frozen C512/O512
operators, each alternative reproduces every source code/header and its own
prior output bits. Smaller source caches require repeated preparation across
four output-channel panels; the memory reduction is not an unconditional
energy improvement.

## Matched numerical contract

The alternatives retain the original local zero-containing affine8 quantizer,
local W8 scales, integer affine correction and FP32 source-scale then weight-scale
multiplications. Early and late inverse associations remain distinct. Each
alternative matches its corresponding control; early/late outputs are not
claimed identical to each other.

Each weight context supplies all64 source windows before the next context.
The direct provider transforms and quantizes only its current K256 row. Its
borrowed256-byte code vector belongs to the declared encoder scratch; there
is no window-sized code cache. The column provider prepares four coordinate
rows per window, reusing the four horizontal intermediates. Early inversion
needs one K group's column at a time; K-first late inversion retains both
K groups' columns. Context and row guards reject reuse before full consumption.

An offline full-cache oracle checks every alternative source row before the
receiving dot. That oracle is separate from the alternative modeled ARG
reservation. The actual probe retains it for verification, so Python RSS is
not a physical allocation proof. The code only prepares a current row/column,
not an uncharged full transformed activation tensor.

## Paid capacity and preparation

The table concerns the same16 disjoint BF16 source patches,64 F2 windows,
C512/O512 and four output panels. All layouts charge source patches, one
K256/N128 W bank and headers,64KiB declared transform/encoder scratch,4KiB
control and a512KiB extra scenario reservation. This source ownership is
more conservative than an adjacent-rectangle/line-cache proposal; the latter's
cohort sizes cannot be imported as measured here.

| Source mode | ARG reservation, bytes | Retained code/header cache, bytes | Source adds over12 cases | Encoded values over12 cases |
|---|---:|---:|---:|---:|
| Full cache, either inverse |1,753,856|536,576|12,582,912|6,291,456|
| Direct, either inverse |1,217,280|0|75,497,472|25,165,824|
| Current column, early |1,284,352|67,072|50,331,648|25,165,824|
| Current column, late |1,351,424|134,144|50,331,648|25,165,824|

Full caching prepares once across output panels. Current-column preparation
repeats four times. Direct rematerialization also repeats, with three additions
per coordinate instead of reusing horizontal intermediates. Both are unchanged
quantizers, so the increased encoding/range work is real rather than a new
quality/precision choice. Complete work comparisons adjust only these source
fields and require every remaining counter to match the corresponding control.

Current columns perform25,755,648 logical code/header write bytes and the same
read bytes across the twelve cases. Direct mode has no window-sized code-cache
accesses, but still needs its encoder scratch and source reads. Source operand
uses are100,663,296 scalars direct and50,331,648 with columns; these are not
physical SRAM accesses if additional line/register reuse serves those uses.
Scratch, range detection, encoding, packing and bank service need their own
physical implementation and costs.

Fourfold range observation describes these executed providers, not an unavoidable
cost of all rematerialization. A stronger control can retain scales and centers
learned during the first N-panel visit and reuse them while the same source
cohort remains immutable. That needs a paid header cache and invalidation on
source change; it would still regenerate coordinates and codes. It has not been
executed here and must precede claims about the minimum observer cost.

At these fixed cohort sizes, all alternatives still use1,536 weight contexts
and50,331,648 fixed FP32 array-output bytes per campaign. The earlier logical
RESULT counts remain226,492,416 bytes early and163,577,856 late. Source cache
choice does not itself earn fewer weight programs. Larger feasible cohorts
might do so, but require a complete revised schedule and stronger resident-
weight controls before a system benefit can be claimed.

## Evidence and implication

Four complete campaigns execute public source
`edf74e0804e965703e8fd12e4fb09f55bad2bef5`, clean. Every campaign verifies
1,572,864 output words; together they check6,291,456. Each retains independent
FP64 checks of12,582,912 integer-product words. Maximum RSS is93,296–93,756KiB
under200MiB/no swap/one CPU. No Torch, model construction, new input, full-network
trajectory, GPU run or stored output/intermediate tensor copy is involved.

The extended independent symbolic auditor reconstructs both source counters
and aligned ARG layouts, then checks RESULT access order against saved hashes.
Direct/column pairs pass, as does the older full-cache pair. Four mutations
(cache-write count, retained K-group count, overlapping arena and unpaid
source repetitions) are rejected. Forty-nine focused tests cover source bits,
context lifetimes, receiver composition and original arithmetic controls.
The [capsule](statistics/2026-12-07-current-affine-source-lifetimes/README.md)
preserves eight reports and twenty-one attachments; all29 Git blobs verify.

These are established rematerialization/reuse controls, not a new quantization
principle or completed PhD contribution. They close a numerical comparison gap:
the older symmetric raw-column provider did not establish this affine8 result.
A useful joint policy must beat the appropriate source/weight/result controls
with its observer, conversion, storage and quality costs included. Smaller
reservations or fewer products alone do not prove that result.
