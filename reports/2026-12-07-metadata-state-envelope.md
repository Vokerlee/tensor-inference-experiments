# Encoded exponent feedback works locally, but does not beat plain FP16 here

Replacing the decoded-old-state maximum with an encoded exponent envelope
preserves all twelve sampled LTX outputs and quality metrics exactly. It removes
the old FP32 range observation from the controller, replacing it with a narrow
post-encoding reduction and a larger stored header. Header placement can erase
the full-M256 capacity advantage. Ordinary FP16 remains a successful simpler
control, so this scale-only branch is parked unless a real range/service need
is demonstrated; it is not selected as a practically useful optimization.

## Causal algorithm and numerical domain

The [preceding early-header algorithm](2026-12-07-early-partial-header.md) bounds
one K256/N128 group's weighted product from current source scale, mode/center
and two weight-only scalars. Let B_group be that computed FP32 bound. It used
P=max_n abs(p_n), where p is the decoded old state, to select the next exponent
from B=F32(P+B_group) before the new receiving multiply. This required an old
FP32-vector reduction/prefetch in the controller.

Now let h_n be an already-stored FP16 payload and e its shared power-of-two
storage exponent, so decoded p_n=F32(2^e*h_n). Ignore sign bits, reduce the
5-bit FP16 exponent fields to E, and OR magnitude bits to distinguish all-zero
payloads. For finite nonzero payloads, E is in 0..30 and

`abs(p_n) <= F32(2^(e+E-14)) = P`.

E=0 covers subnormals conservatively; its bound can be much looser for tiny
values. All-zero payloads use a reserved I16 sentinel and P=0. Finite-range
failures are explicitly unsupported, without an unpriced raw fallback. RNE
FP32 and the same exact-I8 product contract as the previous receiver are still
assumed; analog arithmetic is a separate error channel.

The envelope is generated AFTER encoding the current state and can select only
a LATER update's exponent. The current scale never depends on its new output
maximum. Store two I16 fields per row/N128 panel: e and the exponent of P,
four logical bytes total. The next controller decodes P without reducing or
prefetching the old FP32 vector. The ordinary accumulation still reads/decodes
the old state; that work is not removed.

Refreshing from actual encoded exponent fields avoids feeding only an inflated
conservative scale back into itself. A directed 64-update test retains exact
small sums without exponent runaway. Exhaustive tests cover every finite FP16
magnitude and both signs at three shared scales, including zeros/subnormals.
These are standard exponent bounds and format properties, not new theorems.

## Actual result and independently checked costs

The [immutable capsule](statistics/2026-12-07-metadata-state-envelope/README.md)
preserves all statistics, source versions, resource logs and 78 passing tests.
Independent replay uses a numerical frexp derivation, not producer bit-field
helpers. All 196,608 new output words and 14,976 envelope/header/prefix records
match, as do the original integer chains, six input-policy controls and event
counts. Final hashes and metrics match the previous early scaled-FP16 candidate
on every call. No underflow-to-zero or same-state actual-max discrepancy occurs.

| Role, six calls each | Pre-store SSE versus native-weight reference | Final BF16/native SSE | Bound / actual maximum: median / p99 / maximum |
| --- | ---: | ---: | ---: |
| FFN | 32.272457 | 41.820404 | 9.232 / 93.280 / 435.925 |
| Attention output | 217.050677 | 253.186109 | 8.857 / 58.041 / 121.468 |

There are four sampled rows per call, not changed full-network trajectories.
The [earlier quality caveat](2026-12-07-partial-state-storage.md) remains: against
older shared inputs with FP32 state, FFN pre-store SSE is lower, but final
BF16/native SSE is about 1.06% higher. Strong affine9 retains a different
quality/correction tradeoff. No equal-task Pareto or whole-video result follows.

| Logical service across all calls | Decoded-old-state variant | Encoded-envelope variant |
| --- | ---: | ---: |
| Old FP32 values observed for scale selection | 7,471,104 | 0 |
| Encoded 5-bit exponent fields reduced after storage encoding | 0 | 7,667,712 |
| Encoded magnitude values OR-reduced | 0 | 7,667,712 |
| Feedback payload bytes written, also read | 15,335,424 | 15,335,424 |
| Feedback header bytes written, also read | 119,808 | 239,616 |

The envelope variant also consumes 58,368 prior-envelope rows for noninitial,
nonterminal prediction. Other scalar bound products/additions/exponent queries
and prepared weight-header visits remain. Narrow comparisons/ORs are not free,
and logical values are not SRAM transactions, switching energy or cycles.
The matrix port still emits 128 FP32 values/512 bytes; the downstream codec
does not double that port. No extra receiving controller GEMM is introduced.

A streamed implementation can write encoded payload before its envelope header
is ready only with an explicit row-valid/commit protocol. Header reduction,
commit latency, pending records, read hazards and bank ports need a schedule.
No free overlapping FIFO or direct RESULT-to-ARG path is assumed.

## Header placement is part of the algorithm

The accepted ledger charges separate eight-byte weight-bound metadata per
context beyond the older 64-byte descriptors. The earlier descriptor-only
ledger is preserved as a lower-bound control. Both use captured full shapes
M256/N4096/K4096 or K16384, shared 2MiB ARG, 2MiB RESULT and on-chip 64MiB
general memory. Forty-eight placement/queue/alignment scenarios are retained.

With no pending LOW queue and row alignment 1:

| State format / header location | Maximum M rows | M tiles for M256 |
| --- | ---: | ---: |
| FP32, no header | 128 | 2 |
| Plain FP16, no header | 256 | 1 |
| Two-byte scaled-state header in RESULT | 254 | 2 |
| Four-byte envelope header in RESULT | 252 | 2 |
| Four-byte envelope header in ARG | 256 | 1 |

Thus inline metadata removes the one-tile advantage over FP32 at this exact
boundary, while plain FP16 retains it. Alignment64 makes either inline-header
variant use at most192 rows. With a declared128*544-byte LOW queue, inline
four-byte headers allow243 rows versus247 when placed in ARG; raw FP32 allows123.
These are capacity scenarios, not measured native tiling restrictions or clocks.

The ARG envelope scenario reserves 1,407,296 bytes including all32 current
weight banks, extra weight-bound scalars, source raw/carrier/LOW packets and
four-byte state headers. It requires a proposed header write/access path or
separately priced staging through general memory. Neither is known to exist.
Conversely, placing headers in RESULT still needs ports and commit handling.
Zero queue requires a proven streaming/join design; source corrections may
still need queues. The named M-outer weight-promotion ledger is not external
DRAM traffic or a global minimum; N-outer/source-rematerialization remains a
strong alternative.

## Prior work, branch decision and next useful comparison

[Flexpoint, §§3.2–3.5](https://proceedings.neurips.cc/paper_files/paper/2017/file/a0160709701140704575d499c997b6ca-Paper.pdf)
already chooses output exponents early to avoid high-precision retention and
collects post-operation extrema for later predictions. PsumQuant already
predicts live partial-sum scales, and HBQ connects compressed states to larger
tiles. A deterministic current-input bound has different assumptions from
history or calibrated predictors, but those differences alone do not prove
novelty or practical superiority.

Ordinary FP16 supports all measured finite ranges without either observer or
header. This experiment therefore closes the small metadata-feedback branch
as numerically feasible but practically unproven here. Keep code, negative
findings and all statistics; do not extend it with arbitrary exponent sweeps
or use contrived overflow examples as deployment evidence.

The next stronger control is a crossed comparison of the best input encodings
and plain FP16 feedback: uniform affine9 and shared-half-step need their own
recurrent-state results, rather than comparison only against their FP32-state
outputs. Reuse already-computed products, keep rounding/work definitions fixed,
and compare quality with correction/traffic and feasible loop schedules.
The broader Winograd/im2col and data-feed investigation remains active; scale
bookkeeping is not a replacement for a practical PhD algorithm.
