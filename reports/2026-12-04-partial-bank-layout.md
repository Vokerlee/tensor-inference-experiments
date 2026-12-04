# Partial-vector packing depends on lifetime and bank allocation

Continuous lane packing reduces sampled physical store bytes by 31.65%
against fixed INT24 with the same exponent metadata. Resetting after four
vectors retains a 30.35% reduction. Allocating a whole bank word per vector
instead expands the stream. This is a conditional storage result, not a
measured energy or accelerator speedup.

## Numerical and service contract

The [retained evidence](statistics/2026-12-04-partial-bank-layout/README.md)
reuses the earlier four LTX transformer receivers, three invocations, four
selected rows and RNE/one stochastic-rounding control. Across 24 cases there
are 122,880 N128 vectors. These are selected operator samples, not independent
full-network runs or an observed hardware output trace.

Each of 128 lanes has 32-bit bank words; one full-width access transfers
512 bytes. Adaptive vectors use zero, 16 or 24 bits per lane and carry one
tag plus a two-byte exponent. Fixed INT24 uses two-byte exponents without
width tags. Segment tails, an adaptive random-access offset directory and
512-byte-aligned metadata transfers are charged. The global geometry header
is included. Zero-width vectors do not occur in these data.

The packer actually produces and restores bank words, including sign extension,
cross-vector carries, directory offsets and padded tails. All original integer
partials, FP32 rescaling and ascending-K sums remain byte-exact. Independent
per-lane byte concatenation verifies 240 layouts; a separate service auditor
checks 2,160 queue traces for feasibility and earliest possible admission.

## Physical byte inventory

Both rounding controls are aggregated; they are not independent samples.

| Allocation / representation | Data accesses | Metadata accesses | Store bytes |
|---|---:|---:|---:|
| Continuous, adaptive | 62,593 | 744 | 32,428,544 |
| Continuous, fixed INT24 | 92,160 | 504 | 47,443,968 |
| Continuous, FP32 | 122,880 | 0 | 62,914,560 |
| Four-vector segments, adaptive | 63,554 | 984 | 33,043,456 |
| Four-vector segments, fixed INT24 | 92,160 | 504 | 47,443,968 |
| One-vector segments, adaptive | 122,880 | 1,704 | 63,787,008 |
| One-vector segments, fixed INT24 | 122,880 | 504 | 63,172,608 |

Continuous M/G/N and G/N/M traversals have equal aggregate byte counts;
the two four-vector segment orders also tie. Their per-call service traces
are retained separately. Orders permute only the four sampled rows and do
not establish whole-layer input/weight reuse costs or producer feasibility.

## Conditional store service

With one vector arriving per tick and a store accepting one full-width word
per tick, compression gives essentially no finish-time benefit: ingress
limits this model. At one store access per two ticks and four waiting slots,
the sum of continuous adaptive case finish times is 126,746 assumed ticks,
versus 185,352 for fixed INT24 and 245,760 for FP32. These sums aggregate
separate cases; they are not a measured sequential application runtime.

The model charges a two-tick adaptive observer delay, a raw-vector delay
buffer, lane reservoirs, metadata staging and finite queues. That delay is
an assumption, not a synthesized implementation. The reader, scaler, adder,
reordering, SRAM organization and energy are not implemented by this model.
Fewer accesses help only if their cost exceeds these additional components.

## Stronger baselines and next discriminating question

The numerical reference materializes partials, but hardware need not do so.
Retaining one sampled N128 panel across four rows needs 2 KiB of FP32 state;
the whole sampled output is 64 KiB for every call. Internal accumulation can write
each final vector only once. External SRAM accumulation instead incurs
read/modify/write feedback. Neither choice is free: capacity, ports, reuse
distance, dependency latency and arithmetic order determine legality.

Thus adaptive storage of all unscaled partials is not yet a strong standalone
optimization. The next question is whether exact compression of the *updated
FP32 accumulation state* can reduce feedback traffic at fixed addresses,
while competing against near-core retention and fixed INT24. Variable-size
updates that relocate neighbors or require full ping-pong buffers must be
charged explicitly. Metadata sent through a full-width data port can erase
a one-word saving. A result based on four selected rows remains exploratory
until actual producer order and whole-network quality/cost controls support it.

Known comparators include [Keller et al.](https://d1qx31qr3h6wln.cloudfront.net/publications/C02-1.PDF)
with local 24-bit partial sums and the [NVDLA CACC](https://nvdla.org/hw/v1/ias/unit_description.html)
assembly/delivery hierarchy. These already establish important local-retention
and fused-output baselines; width packing alone is not a novelty claim.
