# Exact FP32 feedback storage with fixed-address slabs

Four FP32 vectors can occupy three active bank words per lane when every
value lies exactly on its proposed signed-INT24 binary grid. Otherwise the
slab stores the four original FP32 words. The implementation preserves every
tested recurrent prefix and never relocates neighboring slabs. This is a
storage component with conditional traffic benefit, not a demonstrated new
accelerator or whole-network energy optimization.

## Algorithm and arithmetic boundary

Each fixed slab reserves four 128-lane, 32-bit bank words: 2,048 data bytes.
A separate 16-byte control record contains a mode, four INT16 exponents and
reserved zero bits. Compact mode accesses the first three words; the fourth
remains stale. Raw mode accesses all four. Data capacity stays FP32-sized,
plus 0.78125% control capacity. There is no capacity reduction or ping-pong
allocation advantage.

For each K group, load the old FP32 state, perform the original FP32 addition,
then test and encode the result. A normal FP32 value has an integer significand
I and binary exponent e; the proposed grid exponent ell requires q=I×2^(e−ell).
The encoder uses bit extraction and bounded shifts. Right shifts must discard
only zero bits; signed INT24 bounds must hold. Negative zero and nonfinite
patterns force raw fallback, preserving their original bit patterns.

Current proposed grids are prefix minima of combined source/weight POT scale
exponents. Eligibility is checked, not assumed from the grid. No extra matrix
multiplication, sorting or FP64 operation chooses the runtime format. This does
not establish implementation latency or synthesized cost. Scalar decoding
recovers exact FP32 before addition. An exact integer sum would be a different
reference: a regression test explicitly demonstrates FP32 rounding loss that
must remain present.

## Retained experiment and independent audit

[Complete evidence](statistics/2026-12-04-quad-accumulator/README.md) contains
48 cases: 24 original operator samples and 24 synthetic nonbinary-rescale
stress cases. The original LTX projections, invocations, four selected rows
and two rounding controls are unchanged. Four sampled rows form each candidate
slab; no observed full-layer producer trace is asserted.

The independent auditor imports neither codec nor producer. It recomputes
ordered FP32 prefixes, uses a separate offline FP64 exact-grid check,
concatenates lane bytes independently, preserves stale fourth words and
checks metadata and traffic counts. All 48 final banks and 61,440 prefix
slabs are checked, including terminal states and both scale controls.
Fifteen targeted tests also cover rational arithmetic, all finite BF16
patterns, special FP32 payloads, transitions and cost/data tampering.

## Feedback traffic and unfavorable controls

The terminal result need not return to feedback SRAM, so its store is excluded
equally. All nonterminal stores and subsequent reads are included. Original
samples contain 29,952 such slabs; only 96 require raw mode. The uncompressed
feedback inventory is 122,683,392 bytes.

| Control access charged per slab read/write | Original feedback bytes | Reduction against FP32 |
|---|---:|---:|
| 16 bytes | 93,069,312 | 24.139% |
| 64 bytes | 95,944,704 | 21.795% |
| 512 bytes | 122,781,696 | −0.080% |

These are alternative access assumptions. In particular, a full-width metadata
transaction **for every slab access** removes the gain. This does not prove
that sharing a wide data port is always unprofitable: coalescing adjacent
16-byte records could amortize transactions, but requires a legal traversal,
cache/staging state, actual read/modify/write behavior and separate verification.

Multiplying each original partial by FP32(1.1) is a synthetic stress test of
the proposed grid, not a proper alternative quantizer or model-quality test.
All 29,952 intermediate stress slabs fall back to raw. Control overhead then
expands traffic by 0.781%, 3.125% or 25% in the three scenarios. Thus the original
result depends on arithmetic structure; it does not apply to arbitrary scales.

## Strong baselines, costs and interpretation

An internal accumulator can retain state and require zero SRAM feedback.
The candidate cannot beat that feedback count. Its relevance requires a real
capacity, ordering or port limitation that makes external feedback necessary.
The sampled final output occupies only 64 or 256 KiB; the experiment does not
prove a full-layer spill requirement. A codec after a fixed FP32 array-output
port also leaves that port unchanged.

The inventory names one 2 KiB full-quad staging requirement, not the complete
hardware footprint. Input/old-state buffering, unpack/normalization, FP32
addition, arbitration, metadata access, mode reduction and pipeline registers
remain to be designed and charged. Current measurements contain no physical
energy, area or chip-cycle evidence. Losslessness is relative to the retained
quantized arithmetic; its full-network quality cannot be inferred from this
storage test.

Local 24-bit sums are already implemented by
[Keller et al.](https://d1qx31qr3h6wln.cloudfront.net/publications/C02-1.PDF).
[ZFPe](https://www.mdpi.com/2079-9292/11/6/858) establishes live activation
compression with a different, lossy contract. Published technical disclosures
also cover [lossless exponent compression and indexed blocks](https://patents.google.com/patent/US20250293703A1/en)
and [return-path partial-sum encodings](https://patents.google.com/patent/EP4109341B1/en).
Exact fallback alone is therefore not a sufficient novelty claim. A defensible
extension must establish a useful combination of arithmetic, state lifetime,
layout and measured hardware cost against these stronger alternatives.
