# Input refinement and stored partial sums: quality versus capacity

On twelve frozen LTX projections, FP16 feedback storage halves logical partial
state payload with a modest additional local error. BF16 is much worse at the
same 16-bit width. This is a useful combined input/state baseline, not a new
partial-sum format, proven energy gain or full-model result.

## Controlled recurrence and evidence

All four state formats consume identical already-computed weighted products.
Each K256 update is FP32; only nonterminal feedback is stored as FP32, FP16,
BF16, or FP16 with one power-of-two exponent per row/N128 panel. The terminal
state and bias are not feedback-encoded. The original FP32 prefixes and entire
original twelve-call dictionaries remain exact. No additional decision GEMM,
activation calibration, changed neural trajectory or new weight download is
introduced. Unsupported finite range raises an explicit failure, without an
unpriced FP32 escape.

The [immutable capsule](statistics/2026-12-07-partial-state-storage/README.md)
preserves complete statistics, executed sources and resource records. The
independent audit imports neither producer codec nor probe: 786,432 stored-
policy output words, 44,928 prefix-factor records and 15,360 exact FP32 prefixes
match, alongside original product/hash/work checks. Fifty-three tests pass.
All twelve cases support all four formats in the sampled ranges. Runs use
200MiB/no swap/one CPU and do not load a model through Torch.

## Actual pooled local quality

Each role includes six calls: blocks 0/23/47 and denoising steps 0/49, with four
sampled rows each. SSE is a sum of squared output differences, not task quality.
The FP64 reference uses the native BF16 weights. Final BF16/native comparison
also contains native implementation differences and output rounding.

| Role / stored state | SSE before final store | SSE after BF16 store versus native | Additional SSE versus same-input FP32 state |
| --- | ---: | ---: | ---: |
| FFN / FP32 | 28.654060 | 35.653536 | 0 |
| FFN / FP16 | 32.272457 | 41.820404 | 3.542783 |
| FFN / BF16 | 231.080552 | 251.324370 | 202.956977 |
| FFN / scaled FP16 | 32.272457 | 41.820404 | 3.542783 |
| Attention / FP32 | 214.577393 | 248.249993 | 0 |
| Attention / FP16 | 217.050677 | 253.186109 | 2.395658 |
| Attention / BF16 | 355.857174 | 395.569414 | 139.772045 |
| Attention / scaled FP16 | 217.050677 | 253.186109 | 2.395658 |

Against the [older shared-half-step input plus FP32 state](2026-12-07-header-endpoint-receiver.md),
FFN pre-store SSE falls from 34.631184 to 32.272457 despite FP16 storage.
However, final BF16/native SSE rises from 41.380415 to 41.820404 (about 1.06%).
Neither comparison may be omitted. Strong affine9 retains its prior quality
advantage and different correction costs; this experiment does not prove a
Pareto improvement at matched task quality. Improved input fidelity requires
more sparse repair work than the older shared-input scheme.

Plain/scaled FP16 have essentially equal pooled errors here, but their FFN
outputs are not asserted bit-identical: scaling can change subnormal rounding.
A power-of-two scale preserves normal FP16 relative precision; it does not
supply additional significand bits. BF16's wider exponent range does not make
it a good recurrent state format for these finite ranges. Prefix transferred,
local and cross-term errors are retained rather than assumed independent.

## Logical bytes and conditional full-shape capacity

There are 59,904 nonterminal row/N128 stores across all calls. FP32 writes
30,670,848 payload bytes; either 16-bit format writes 15,335,424. Reads equal
writes. Scaled FP16 additionally writes/reads 119,808 header bytes each. These
are logical payloads, not SRAM transaction or energy measurements. The array
still emits 128 FP32 values/512 bytes per output vector; a downstream codec
does not double this port.

Full captured shapes are M256/N4096/K4096 and M256/N4096/K16384. The ledger
reserves both operands in the shared 2MiB ARG and partial states/declared LOW
queues in 2MiB RESULT; general memory is 64MiB on chip. Per K group it charges
all 32 N128 W banks, scales, SUMW and descriptors (1,075,200 bytes), source
raw/carrier/LOW/header state (1,168 bytes per row), a 64-byte source descriptor
and optional state scale headers. No raw source removal is credited.

| Pending LOW rows | Declared M alignment | FP32 rows / M tiles | FP16 rows / M tiles |
| --- | ---: | ---: | ---: |
| 0 | 1 or 64 | 128 / 2 | 256 / 1 |
| 128 | 1 | 123 / 3 | 247 / 2 |
| 128 | 64 | 64 / 4 | 192 / 2 |

Each queued LOW record is a proposed 544 bytes, including port payload and
metadata. Alignment 1/64 are alternatives, not known native ISA constraints.
With no queue, FP16 M256 occupies exactly 2MiB RESULT, leaving no room there
for additional state. Zero queue needs a separately proven streaming/join
schedule. Scaled headers occupy ARG, whose largest listed reservation is
1,390,656 bytes. Reserving them does not prove an access port or timing.

Fewer M tiles can reduce W-context promotions under the named
M-outer/K-inner/N-inner schedule. These are movements from an unspecified
source hierarchy, not necessarily DRAM loads or a global minimum. An N-outer
schedule can keep an M256/N128 FP32 state in 128KiB, but may rematerialize
sources for 32 N panels: the full K16384 I8 source alone is 4MiB and does not
fit ARG. Source/header caches and other loop orders remain strong controls.
The prepared FFN W matrix plus scales/SUMW also exceeds general 64MiB, so
whole-weight residency cannot be assumed. Bank conflicts, ports, lifetime
overlap, correction queues and energy coefficients remain unvalidated.

## Prior-art boundary and useful next experiment

[HBQ](https://arxiv.org/html/2609.00450v1) already combines online compressed
partial-state storage with larger tiles/fewer reloads; APSQ uses grouped trained
partial-sum quantization, and
[PsumQuant](https://proceedings.mlr.press/v306/hwang26a.html) learns an input-aware
scale predictor. The broad combination is established. The
[partial-sum disclosure](https://patents.google.com/patent/EP4109341B1/en),
Figures 1C/1D and encoding description, explicitly includes FP16/BF16 and
scaled integer-to-FP16 conversion. These controls are not claimed as new.

The next concrete candidate is an early conservative FP16 state exponent,
computed from current source headers, weight-only bounds and the prefetched
old state, before the new array output arrives. Test whether this avoids a
new-output max/holding dependency without harmful underflow or expensive
metadata. Maintain actual-max scaled FP16 and plain FP16 as controls. Norm
bounds and power-of-two scaling are standard; any useful contribution must
come from the concrete service/quality tradeoff, not naming that identity.
