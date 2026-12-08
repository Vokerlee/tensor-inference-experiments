# Exact prefix retention and the boundary that produces result traffic

On the existing LTX partials, a guarded integer prefix reduces fixed-width
returns from122,880 to3,278 while preserving the original FP32 sequence.
However, ordinary FP32 accumulation near the matrix block needs only3,072
returns; FP32 computation with the same compact-state format needs3,260.
**Retention before the interface explains the large traffic difference.**
It is not an incremental return-count advantage of integer addition.

## Data and arithmetic contract

Reuse the [archived twelve-call integer arithmetic sample](2026-12-04-lossless-integer-partials.md):
four receiving projections in the first/last LTX-Video0.9.7-dev transformer
blocks, three denoising invocations and four sampled rows per call. RNE and
one stochastic-rounding variant are arithmetic controls, not independent
videos. K4096/K16384 reductions have16/64 groups; N4096 gives32 N128 panels.
This is separate from the later128-token contiguous input study.

Each incoming vector contains128 signed integer dot results `d` and one
combined POT exponent `e`. The partial is `FP32(d × 2^e)`. The parent fixes
ascending-K FP32 addition, bias addition and the final BF16 store. Individual
K256 dots satisfy `abs(d) <= 256 × 127² < 2²²`. No new multiplication, weight,
model, capture or output tensor is generated here.

The proposed integer state is `q × 2^ell`, with signed24-bit `q`. At each
current contribution, align both integer operands to `min(ell,e)`. Accept
only bounded INT32 shifts/addition and a signed24-bit resulting sum. The
normal finite exponent domain is checked. These accepted results are exactly
representable in FP32, so the existing addition does not round them.

At the **first** rejected update, emit the preceding exact FP32 prefix and
the current ordinary partial, then keep ordinary ascending-K returns for the
remainder. At completion without failure, emit the prefix once. Incoming
products are unchanged. INT64 in the prototype only checks a proposed bounded
INT32 implementation; it is not a free hardware datapath.

This extends an existing guarded-accumulation component to a different return
placement. Integer/exponent caches, overflow finalization and resident cache-I/O
reductions are already disclosed in
[Zhang et al.](https://patents.google.com/patent/US20250284460A1/en).
[MGS](https://www.eecs.harvard.edu/htk/static/files/2026-ipdps-natesh-kung-kong.pdf)
also supplies guarded narrow/wide and exponent-binned controls. Their numerical
contracts must be compared explicitly with the original FP32 order here.

## Why a later chunk cannot simply restart

Exact integer sums inside chunks do not ensure the same outer FP32 sequence.
For `S=2²⁴`, ordinary FP32 `(S+1)+1` equals `S`, whereas `S+(1+1)` equals
`S+2`. The prototype checks this example. Its first-failure rule flushes the
original prefix and continues the original sequence; it does not reassociate
later chunks. Arbitrary native FP8/BF16 partials or general scales do not
automatically satisfy this integer/POT contract.

## Strong controls and complete return counts

The table pools both arithmetic controls. All packets retain128 FP32 values;
reducing their count requires accumulation **upstream** of that interface.
No product or row of the ordinary multiplication is removed.

| Policy | Return packets | FP32 payload bytes |
|---|---:|---:|
| Return every K partial | 122,880 | 62,914,560 |
| Integer prefix, shifts through4 | 38,296 | 19,607,552 |
| Integer prefix, shifts through8 | 3,278 | 1,678,336 |
| FP32 compute + same compact state | 3,260 | 1,669,120 |
| Full FP32 near-core accumulation | **3,072** | **1,572,864** |

Eight-position and31-position shift limits give identical counts in this
sample. At limit8,18 contexts reject integer retention and206 ordinary
partials follow their flushed prefixes. The compact-FP32 control can include
the failing addition in its emitted prefix, removing18 more packets. Its
normalization, lattice admission, decode and FP32 addition remain work.

The initial four-row shared guard is retained as a separate numerical control.
It produces3,488 returns at limit8. Joint admission across four rows needs its
own buffering; the finite transport model below uses only single-row decisions.

Full FP32 near-core retention is a known strong baseline. The
[NVDLA CACC flow](https://nvdla.org/hw/v1/ias/unit_description.html) already
describes resident accumulation with assembly-memory feedback. This precedent
does not imply our target already has the same placement, ports or format.
Internal reads/writes do not disappear when an external return is removed.

## Finite queues and explicit control traffic

Replay actual saved decisions in panel/K/row order, with four physical row
contexts, one output packet per abstract opportunity and no same-row update
forwarding within an opportunity. Offered input rates1/5/10 and complete
update capacities1/4 are declared alternatives. A FIFO holds1 or4 full payloads;
a two-packet failure burst can hold an incoming raw result and backpressure
the producer until both packets enter the FIFO.

Variable prefix/direct packets additionally carry a declared8-byte header on
a separate1- or8-byte-per-opportunity control link. Fixed raw/full-FP32 streams
use implicit order. The last header cycle can also transfer the payload;
headers of consecutive packets do not overlap. This is a conservative explicit
framing choice, not a lower bound or an implemented ISA.

A separate compact control uses the actual static domains: four row contexts,
32 N panels and16/64 K groups need2 row bits,5 panel bits,4/6 group bits
and one prefix/direct bit. The resulting12/14 bits occupy **two bytes**.
The group field denotes prefix-end-minus-one or the ordinary group index.
Initial one-group packets use a canonical prefix code. Unused padding and
out-of-domain fields are rejected. This applies within one separately drained
command epoch; larger shapes or interleaved commands require an appropriate
format or epoch contract. It is not a universal two-byte ISA header.

For offered rate5, update capacity4 and FIFO4, summed opportunities over the
24 separately initialized arithmetic cases are:

| Policy | Control1 B/opportunity | Control8 B/opportunity |
|---|---:|---:|
| Raw returns | 122,904 | 122,904 |
| Integer prefix, shift4 | 312,768 | 56,312 |
| Integer prefix, shift8 | 38,990 | 30,920 |
| FP32 compute + compact state | 38,846 | 30,904 |
| Full FP32 near-core accumulation | **30,816** | **30,816** |

With the same decisions, queue model and two-byte shape-derived tags:

| Policy | Control1 B/opportunity | Control8 B/opportunity |
|---|---:|---:|
| Raw returns, implicit order | 122,904 | 122,904 |
| Integer prefix, shift4 | 91,808 | 56,312 |
| Integer prefix, shift8 | 31,222 | 30,920 |
| FP32 compute + compact state | 31,186 | 30,904 |
| Full FP32 near-core accumulation, implicit order | **30,816** | **30,816** |

Thus the shift4 loss against raw returns on the narrow link is specific to
the conservative eight-byte framing; it disappears with a legal compact tag
in this configuration. Ordinary FP32 retention remains stronger in both
tables. Across2,880 unchanged profile configurations, compact framing gives
864 shorter schedules and2,016 identical ones; none is longer. At control8,
both formats occupy one header-service opportunity, so schedules are unchanged.

A large payload reduction can still lose against raw returns when metadata
service is narrow, as the shift4 condition shows. At offered rate1, FIFO4 and
control8, raw/full-FP32, compact-FP32 and shift8 require122,904 opportunities;
shift4 is slightly worse at122,924. Output suppression does not accelerate
an input-limited producer. Faster offered rates do not
prove that a real im2col path, transform, memory or photonic input can supply
them. The full FP32 control remains at least as strong in these comparisons.

State inventories separately reserve compact3-byte versus FP32 four-byte
values, aligned context metadata, full-payload FIFO storage/descriptors,
producer capture registers and1,024 update-register bytes per configured
update unit. Compact encoding/bank access is not a delivered native memory
implementation. Equal update capacities do not establish equal area, clock,
latency or energy for integer guards, compact-FP32 and ordinary FP32 units.
Array fill/drain, source/weight delivery and full memory scheduling remain
outside this model. Opportunities are not measured chip clocks or speedups.

## Verification and research decision

All336 numerical scenarios preserve every original FP32 prefix and final
result;288 initial records remain unchanged. The independent audit checks
3,072 scalar-vector prefix lengths and15,728,640 rescaled partial words.
Every finite profile preserves per-context K coverage and output order:
120 programs and4,320 profile cases are recounted;96 small complete FIFO
traces pass a separate auditor, and four corrupted traces are rejected.
These trace checks are not a physical timing proof for every real case.

The [compact-framing capsule](statistics/2026-12-08-ltx-span-framing/README.md)
adds an independent binary-string parser and exhaustive enumeration of all
65,536 two-byte words for each of the two LTX shapes and a non-power-of-two
shape, plus all256 words for a one-byte singleton shape. It checks44,834
actual tagged packets, all120 programs and2,880 profile configurations;
96 small complete queue traces pass and four corrupted traces are rejected.
This changes metadata service, not numerical values or arithmetic decisions.
The maximum peak across these two new jobs is71,098,368 bytes, with no
high/max/OOM events under the same resource guard.

[Complete statistics and reproducible sources](statistics/2026-12-08-ltx-deferred-return/README.md)
retain every shift limit, both controls, FIFO variants and framing assumptions.
The maximum numerical-job peak is135,340,032 bytes under the3GiB/no-swap guard,
with no high/max/OOM events in the successful jobs.

Keep this as an exact transport/control component and a stronger comparison
baseline. It demonstrates how return placement changes the question, but does
not establish a new accumulation principle, end-to-end energy gain or better
model quality. A combined frontend/retention design must beat the ordinary
near-core accumulator after paying both its input and output paths.
