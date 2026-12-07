# HIGH reuse after removing the intermediate-product FIFOs

The [previous receiver](2026-12-07-high-fifo-receiver.md) established exact
HIGH-product sharing but used a deliberately explicit store-all return ledger.
A stronger direct control can also avoid those FIFOs: emit HIGH before LOW,
retain the unscaled HIGH operand, and sample it when LOW reaches a fixed
postprocessing pipeline. The [new evidence](statistics/2026-12-07-tagged-high-stream/README.md)
implements and checks this dataflow for both controls.

## Exact values without an M-row product FIFO

At each fixed W8/K256/N128 context, a new effective HIGH pattern emits a HIGH
seed before its LOW. An exact repeat emits LOW only. A zero-HIGH row bypasses
the correction without clearing the previous nonzero HIGH operand. Delayed
valid/mode tags preserve packet order. LOW samples its own center, scale and
the currently valid unscaled HIGH; a later seed may overwrite the operand
while the older row continues through postprocessing.

The integer merge precedes source scaling, then per-column weight scaling.
Ordered FP32 K-group accumulation and one final bias addition are unchanged.
Both controls match the prior real-weight receiver for every checked integer
and final FP32 word:31,457,280 integer comparisons and786,432 final comparisons
across two variants. Unique coverage remains15,728,640 integer and393,216 final
words on all captured rows/fullK, firstN128 panel only. Seven in-flight rows
suffice for the tested seven-slot retirement pipeline.

Only six selected weight panels and bias slices are rehashed in this follow-up;
the earlier full-weight identities remain parent provenance. No additional
model, activation/output tensor archive, decision GEMM or network calibration
is introduced. This preserves the fixed affine9/W8 baseline; it does not
establish that this baseline retains generated-video quality.

## Fewer packets can leave completion almost unchanged

The schedule sweeps24 explicit contracts across all960 measured contexts.
The following slice uses illustrative array latency128, retirement delay3,
one LOW acceptance per slot and per-context draining. All values are abstract
slots, **not target cycles, energy or an optimized whole-layer schedule**.

| Source readiness period | RESULT ports | Direct isolated completion sum | Reused sum | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | shared1RW | 371,520 | 370,893 | 0.169% |
| 1 | independent1R1W | 371,520 | 341,515 | 8.076% |
| 2 | shared1RW | 372,480 | 372,475 | 0.0013% |
| 2 | independent1R1W | 372,480 | 372,223 | 0.069% |
| 4 | shared1RW | 618,240 | 618,235 | 0.0008% |
| 4 | independent1R1W | 618,240 | 617,983 | 0.042% |

Every scenario issues245,760 direct packets versus215,755 reused packets,
12.209% fewer. Nevertheless, a fresh BF16 K256 row contains512 bytes and needs
two source beats at256 bytes/beat. With that readiness period, the input
producer largely determines completion; most saved HIGH packets become idle
slots. A single shared RESULT port independently constrains noninitial K
groups to an old-partial read and a new-partial write. Keeping LOW arrivals on
one phase and writes on the other prevents collisions. Even base retirement
delays require a counted extra stage for this particular phase construction.

Period1 describes already prepared/replayed inputs or another separately
justified feeder. It is not a one-cycle fresh-BF16 source. Preparing one source
cohort for reuse across output-column panels may amortize observation/encoding,
but requires paid source storage, replay and weight-context setup. That complete
producer/ARG schedule is not implemented here.

Both FIFO-free controls use exactly119,808 old-partial read frames and122,880
write frames, each512 bytes. HIGH sharing does not further reduce this RESULT
traffic. Thus the earlier store-all write reduction cannot be carried into
this stronger baseline as a reuse-specific benefit.

## Resources and controls still matter

Avoiding an M-row product FIFO does not eliminate storage. This protocol
reserves a512-byte HIGH operand, delayed valid/mode tags, row descriptors,
source-history state for reuse, and fixed postprocessing pipeline registers.
The implementation records a conservative vector reservation envelope rather
than claiming synthesized area. In the fastest-source profiles, up to65 rows
wait for LOW issue:33,280 raw source bytes, or19,240 bytes under the proposed
296-byte encoded-row reservation. Observer, packing, scalar/metadata access
and ARG arbitration costs remain to be established.

The dataflow assumes fixed-latency ordered array output and an available
postprocessor. Reusing shared VPU registers would require reservation/context
semantics; generic vector work cannot silently clobber HIGH. All-array HIGH
seeds simplify this first schedule. Existing direct sparse limits0/1/2/4 remain
strong controls: a win against all-array execution is not dominance over the
best sparse/dense pipeline.

Fewer required array packets offer a possible active-work reduction even when
throughput is unchanged. They do not prove a proportional energy reduction:
HIGH operands, weight/data reuse, operand gating, wire activity and idle/static
cost differ from LOW. There is no physical power or total-energy estimate here.

## Research decision

Exact HIGH reuse survives value and tag replay, so retain it as a valid
component. The near-zero source/shared-port completion benefit is equally
important evidence: do not promote the unrestricted packet reduction into a
standalone throughput result. Prioritize a realizable prepared-source/whole
path comparison and native neural-output validation before another local
threshold sweep. Broader Winograd/im2col and memory/ISA alternatives remain
open; generic operand reuse and pipeline tags are established techniques, not
a demonstrated new PhD contribution.

The combined suite passes205 tests. Both numerical/schedule campaigns complete
inside200MiB without cap/OOM events; the Torch-importing combined suite passes
under3GiB. One earlier undersized combined-test attempt was intentionally
stopped and retained in the resource record. No CUDA time is interpreted as
hardware timing.
