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
