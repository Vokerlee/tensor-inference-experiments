# Do two half-beat feedback records change the FC2 schedule?

The [archived exact-lane comparison](../2026-12-20-feedback-exact-lanes/README.md)
fits one ConvNeXt GRN/FC2 INT8 record with four FP32 escapes and its
metadata in 127 B. It passes 96 of 96 held rows at the 1/128 BF16
receiver allowance. That is a quality sample and gives no certificate
for the full layer or for unseen inputs. This replay grants that
record to an optimistic calendar with the native 3,136-row, K384,
96-active-lane shape. It tests whether spending one 256 B transaction
on two records could justify the format beyond its logical size.

## Matched plans

Use the [full-panel schedule family](../2026-12-20-convnext-full-panel-feedback/README.md)
with the 96-lane shape and K128 issue groups. This is a new timed shape,
not a transfer of the earlier 128-lane numeric result. Keep the N128
return and final FP32 output sizes, fixed input and RHS sizes, bias
path and first-context readiness. Both intermediate writes may use
the compact record. Enumerate complete K and the two split-K orders
with pinned weights, two DMA rates, fixed 128-row context and the
original declared cohort menu. Protect the earliest exact first
context across those placements. At 112 and 128 KiB compare the best
final completions with and without that deadline.

A paired route writes consecutive 128 B slots within the same
context in one transaction per pair. Its two records become usable
at the same issued feedback-write event. The next matrix issue
for the context depends on the reload of all of its records. No
coalescing is granted across separate context events. Compare with
the same logical 128 B slots when delivery needs one full 256 B
transaction for each record, granting free masked writes for that
control. Price pairing both with a free codec and with an optimistic
one vector tick per row per encode or decode and two 512 B scratch
slots. The model omits the work to discover safe records. All these
prices favor narrow selection.

Compare against the existing last-reader alias in a single context
and unchanged separate feedback and result allocations for larger
cohorts. Give the strong static comparison both 256 B FP16 records
and densely stored active lanes across the already adjacent rows of
each context. The dense comparator grants the gather for free and
aligns each context to the transaction boundary. Treat FP32 with the
96 active lanes packed densely as an additional exact comparison.
The final output never uses a narrower word. The hypotheses here
concern intermediate allocation and access, not another quantization
pass on the output.

A final relaxed control deletes all result-port ticks and codec work
for intermediate feedback but preserves its storage, the dependencies,
RHS programming, context traversal and output service. It tests the
zero-transport limit of the same compiled schedules. Independently
paired transactions or a faster codec can only reduce the feedback
component of that model. A different matrix or output order can
change the comparison and is outside this relaxation.

## Results

The archived 127 B format passes 96/96 held rows at 1/128 and 56/96
at 1/256. Fixed FP16 passes 96/96 and 95/96. The service model uses
only the looser threshold as the empirical comparison for granting
half-beat records, including the unmeasured rows for its cost ceiling.

The following are the best final completions of the individual
routes at 128 KiB, with their corresponding first-context completion.
The 112 KiB capacity gives the same choice between the route families.

| DMA rate | Route | First context | Final | Reserved result bytes |
| --- | --- | ---: | ---: | ---: |
| 32 | Exact complete K | 9,216 | 128,704 | 66,560 |
| 32 | Best split with paired half-beats and free codec | 9,216 | 128,768 | 66,560 |
| 32 | Best split with zero feedback transport | 9,216 | 128,768 | 66,560 |
| 256 | Exact complete K | 1,792 | 25,856 | 66,560 |
| 256 | Best split with paired half-beats and free codec | 1,920 | 28,992 | 66,560 |
| 256 | Best split with zero feedback transport | 1,792 | 25,856 | 66,560 |

At slow DMA, for the matching one-context, two-save schedule,
pairing reduces feedback service bytes from 3,211,264 with two
separate one-beat records to 1,605,632. The best exact split,
ordinary static FP16, dense FP16 and both half-beat transports all
still finish at 128,768 ticks. Paying the optimistic one-tick-per-row
codec adds 1,024 B of scratch and keeps the bound on final time.
At fast DMA the best dense FP16 split finishes at 30,560 ticks and
paired half-beats with free codec improve that split to 28,992, but
both miss the protected first-context deadline. The fastest paid
half-beat split takes 34,624 ticks. Zero feedback transport reaches
a tie only. Neither direct byte savings nor common ready times of
adjacent rows are sufficient to beat the exact complete-K route in
this calendar. The single-context high-water mark is set by the final
FP32 return and common staging. Shrinking feedback leaves that
reservation unchanged.

There is no case here for an additional port or a format selector.
An application needs a graph with an independently necessary save,
a storage budget set by live feedback, or a stronger first-output
contract that the complete-K path cannot meet. This conclusion covers
the enumerated schedules and their shared port and buffer model.

## Reproduction

[Recorded routes and timings](result.json) from
[hosted CPU run 50684357610](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50684357610).
Tested source snapshot `snapshot/grn-half-beat-feedback-20261220`.

```sh
python3 scripts/check_grn_half_beat_feedback.py --output /tmp/result.json
```
