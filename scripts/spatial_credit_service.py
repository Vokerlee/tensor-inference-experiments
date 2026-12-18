"""Replay a common spatial return observer after either convolution lowering."""

from heapq import heappop, heappush

from gated_carrier_service import reserved
from ltx_banked_lowering_schedule import RHS_BYTES
from ltx_return_codec import CODECS
from ltx_return_cut_service import Inverse, Link, RECORD, VEC, plan


LEDGER_BYTES = 8 * 4 * 4
SCAN_PASSES = {'cover': 1, 'bins': 2, 'exact': 5}


class ObservedLink(Link):
    def __init__(self, width, scan):
        super().__init__(width, 'fp32', header=int(scan > 0))
        self.scan = scan
        self.observed = 0
        self.formats = iter(())

    def transfer(self, ready, fmt=None):
        assert fmt is None
        self.observed = max(self.observed, ready) + self.scan
        return super().transfer(self.observed, next(self.formats))


def replay(channels, panels, cut, formats, order, width, cap, scan, pooled):
    batches, misses, packets = plan(channels, panels, cut == 'spatial', order, 1, 1)
    needed = RECORD[cut][0] * VEC
    ledger = LEDGER_BYTES if pooled else 0
    credit = (cap - ledger) // needed
    if max(count for count, events in batches) > credit:
        return None

    inverse = Inverse(cut, width, 'fp32')
    inverse.link = ObservedLink(width, scan)
    ready = [0] * 8
    pending = []
    starts, finishes = [], []
    now = 0
    for batch, (count, events) in enumerate(batches):
        while pending and (pending[0] <= now or len(pending) + count > credit):
            now = max(now, heappop(pending))
        start = now
        panel = batch // (8 // count) if order.startswith('weight-major/') else batch % panels
        for mark, earliest, duration in events:
            now = max(earliest, now + duration)
            if cut == 'direct':
                tile = mark
                inverse.link.formats = iter(formats[tile, panel])
                now, finish = inverse.direct(now)
            else:
                tile, plane = mark
                offset = 0 if plane == 11 else 2
                inverse.link.formats = iter(formats[tile, panel][offset:offset + 2])
                now, finish = inverse.accept((batch, tile), plane, now)
            if finish is not None:
                ready[tile] = max(finish, ready[tile])
                starts.append(start)
                finishes.append(finish)
                heappush(pending, finish)
    assert len(finishes) == 8 * panels
    expected = sum(CODECS[mode] + inverse.link.header for group in formats.values() for mode in group)
    assert inverse.link.bytes == expected
    assert all(ready)
    peak = reserved(starts, finishes, [needed] * len(starts)) + ledger
    assert peak <= cap
    done = 0
    for time in sorted(ready):
        done = max(done, time) + panels * 12 + 4
    return dict(order=order, ticks=done, rhs=misses * RHS_BYTES, payload=expected,
                lhs=packets * 256, peak=peak, rms_staging=32 * panels * VEC)
