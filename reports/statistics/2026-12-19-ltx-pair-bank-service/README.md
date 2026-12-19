# Bank service for the LTX inverse working pairs

## Protocol fixed before execution

Check the [28 KiB in-place construction](../2026-12-19-inverse-pair-reuse/README.md)
against the [separate FIFO](../2026-12-19-last-read-static-controls/README.md)
and original named handoff. Freeze the eight-tile call 1 issue and
FP32 update order. Target 29,356 ticks for the unbounded-port
eight-tile replay. At 32 KiB the standalone queue has room for only
four pairs in addition to the working state. Give the queue this full
allowance and retime it. At 36 KiB compare the named pair, aliased pair
and seven-pair queue under identical bank service.

Price reads and writes of the horizontal and handoff pair only.
Keep all other paths at their archived prices. A vector is 512 B.
Compare whole-vector accesses and two-way striping with 512 and
256 B/tick bank ports. Both placements use the same four banks and
the same read/write arrangement in each comparison. Test a shared
port against independent read and write ports. Treat a tick of H
work as a read/modify/write with writes visible at its end. At V
dispatch, read the two completed vectors and keep them live until
the full vertical update finishes. Model no other users of these
ports, so the resulting schedule is conditional on separation of
the remaining destinations and consumers.

Predictions. If striping supplies one full operand transaction per
clock without conflict, reuse can retain its capacity advantage.
A shared port must serialize a read-modify-write even without
cross-tile conflicts. A separately pooled queue can recover some
capacity through stalls. Compare completion at equal capacity, not
just the conflict count. Retain the archived direct route as a
favorable timing control with no additional inverse pair charges.
The 32 KiB partition remains a parameter, not a physical allocation
of the full result SRAM.

## Results

The unbounded interface reproduces 29,356 ticks for the named
handoff, in-place handoff and seven-pair queue. In the finite-port
comparisons, the separate queue may stall before acquiring a slot,
which changes the calendar. Take the four-pair queue as the strong
32 KiB comparison.

| Per-bank bytes/tick | Access arrangement | Striping | In-place 28 KiB | Queue 32 KiB | Named 36 KiB |
|---:|---|---:|---:|---:|---:|
| 512 | Separate read and write | 2 | 29,356 | 29,468 | 29,356 |
| 256 | Separate read and write | 2 | 29,492 | 29,556 | 29,492 |
| 512 | Shared | 2 | 30,068 | 30,100 | 30,068 |
| 256 | Shared | 1 | 31,780 | 31,780 | 31,780 |

The seven-pair queue matches the no-additional-wait calendar at 512
B/tick with two-way striping and separate read and write ports. The
four-pair queue recovers most of that performance while fitting in
32 KiB. In the first row, aliasing saves four KiB and 112 ticks, about
0.38% of the smaller separate queue's time. In the slow shared-port
profile, it saves the same capacity and zero ticks. Thus the frozen
calendar's seven-pair liveness lower bound does not imply that a
smaller queue must lose the overall schedule advantage. The earlier
difference from im2col cannot be attributed to aliasing alone.
Both these result-slot policies remain below the favorable archived
40,112-tick direct timing in this port model.

One-beat split ports allow a start-of-tick read and an end-of-tick
write. Multibeat updates reserve contiguous read and write phases.
The modeled vertical consumer reads the two vectors at dispatch and
holds their addresses through its full update. Phase retiming uses
the existing matrix and inverse ordering, greedily places bank
transactions without reordering them and does not search arbitrary
bank assignments. The lease policy conservatively waits before
starting a separate handoff write. These are constructive schedules
under declared service assumptions, not optimal allocations or
verified physical port counts. Routing, capacity for the receiver,
and other users of the result SRAM are open. Consequently the
specific 32 KiB result partition remains a sensitivity comparison
rather than a hardware requirement.

## Reproduction

Run `python3 scripts/compare_inverse_pair_banks.py` from the repository root.
[result.json](result.json) includes the other split and striping combinations
and the exact timing counters.
[Hosted run 50538366412](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50538366412)
uses [source 7146ead6](https://github.com/Vokerlee/tensor-inference-experiments/tree/7146ead64ae86fe25fd1ea616cb52d0c2bbe42dc).
