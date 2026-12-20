# Priced format choices after a shared Wan endpoint projection

The [endpoint action audit](../2026-12-20-wan-endpoint-actions/README.md)
finds an archive region where the same early codes allow several
receiver outcomes, and gives direct INT8 its BF16 calendar as a timing
proxy. This replay pairs the recorded numerical admissibility sets
with explicit service on the two previously declared local-memory
profiles. It asks which advantage could survive a free selector and
which paths must retain the exact source for a later fallback.

## Matched service and receiver graphs

Keep the original 12 archive regions and their independently audited
variants, the 1/128 RMSNorm tolerance and 1/16 temporal contrast
tolerance. Reproduce the older endpoint timing rows before changing
the cost model. Use the existing six BF16 input arrivals, 32 B/tick
backing, serial intake and local service, physical raw and packed
occupancy, and preavailable weights. Keep the same 12 KiB, 640-tick,
32 B/tick profile and the 16 KiB, 384-tick, 128 B/tick profile. The
calendar concerns one N128 output panel. It does not implement the
code-domain arithmetic or measure a native INT8 device.

For direct INT8 count nine K256 issues per temporal contribution
instead of eighteen K128 issues. In the paid profile, each raw-frame
conversion covers 2,304 values with two 32-lane passes (range and
encode). An optional packed source has 2,368 aligned bytes including
one 4 B scale per input block and is written only after reserving that
space. The existing serial calendar charges its source read,
encoded write and subsequent packed read and unpack. Plain INT8
dispatch from raw pays conversion for each use. Nine partial-vector
rescalings and merges take 36 model ticks per contraction. Add one
plane formation pass to each adaptive Winograd operand, and use the
same temporal inverse and retained endpoint responsibilities as in the
original jobs. For the zero-codec control retain the same issue
geometry and omit extra format operations. For contrast, retain four
512 B normalized outputs, pay their writes and reads, and explicitly
dispatch the vector contrast after all four are ready. RMSNorm can
retire the outputs as in the original calendar.

In the endpoint-only case the first direct contribution and the
first endpoint projection are the same early action. Require this
job to complete before the second frame arrives. The other actions
are chosen with oracle knowledge of the numerical variant, without
charging for a selector. A separate exact fallback first backs the
old BF16 frame, runs the same endpoint arithmetic and may use the
wide direct branch from third-frame availability. The prefix state
becomes unnecessary on that branch. Backing includes writing the raw
frame and each later read. This fallback is a conditional matched
schedule, rather than a mechanism to recognize which variant needs it.

## Results

All archived endpoint timing records reproduce. The common endpoint
prefix also finishes at the same tick on both narrow branches in each
profile (477 and 369 with format service), before the second frame.

| Profile | Receiver | Static wide direct | Common prefix then direct INT8 | Common prefix then endpoint Winograd | Backed exact fallback after prefix |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 KiB, 640 ticks, 32 B/tick | RMSNorm | 3,510 | 4,678 | 7,490 | 4,450 |
| 12 KiB, 640 ticks, 32 B/tick | Contrast | 3,538 | 4,710 | 7,524 | 4,480 |
| 16 KiB, 384 ticks, 128 B/tick | RMSNorm | 2,122 | 3,543 | 4,914 | Prefix misses ingress |
| 16 KiB, 384 ticks, 128 B/tick | Contrast | 2,150 | 3,575 | 4,948 | Prefix misses ingress |

Numbers are model ticks. Keeping raw lets the wide static schedule meet
all twelve archived regions under both contracts. With free format
work, the changed issue width gives a nine-tick oracle advantage at
one contrast region (call 94, position 0) in each profile. It does not
survive the paid serial schedules. For the backed exact path the
profile with slower arrivals can finish even its priced first projection
at tick 621, ahead of the second frame at 640. At the faster profile
an initial store to backing and reload consume 144 + 144 model ticks.
Adding its 36 local-read, 9 issue, 144 conversion and 36 merge ticks
makes the first paid endpoint finish no earlier than 513, beyond the
required tick 384. This is a bound for the declared serial backing
route. An ingress fanout or a separate on-chip exact copy needs a
different resource ledger.

With the original discarded, the same controlled contrast region can
sometimes use direct INT8 and sometimes requires the common endpoint
Winograd path. Pricing makes the gap 2,814 ticks and 1,373 ticks on
that region in the two profiles. Each diagnostic still has two regions
without a certified common endpoint-only action. On the balanced
subset the timed ambiguity does not appear. This preserves a limited
information result and supplies no advantage over keeping raw and
using wide direct under either paid profile. Data dependent early
choice, asynchronous codec overlap, native finite output bits, and task
quality beyond these receivers are outside the result. The serial
contract is inherited from the earlier model and excludes speculative
computation across an intake boundary.

## Reproduction

[Recorded action costs and receiver cases](result.json) from
[hosted CPU run 50683765459](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50683765459).
Tested source snapshot `snapshot/wan-endpoint-paid-paths-20261220`.

```sh
python3 scripts/check_wan_endpoint_paid_paths.py --output /tmp/result.json
```
