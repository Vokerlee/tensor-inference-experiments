"""Price a backed two-site residual strip on the archived LTX result banks."""

from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from compare_inverse_pair_banks import Calendar, Ports, run
from audit_ltx_streamed_inverse_service import request_plan
from replay_inverse_pair_reuse import PANELS, TILES, VECTOR_BYTES


SOURCE = Path("reports/statistics/2026-12-19-ltx-pair-bank-service/result.json")
STRIP_WORDS = 8
HANDOFF_PAIRS = 4


def free_of_handoff(timeline, words, start, end):
    return not any(start < last and first < end
                   for pair in {word // 2 for word in words}
                   for first, last in timeline.get(pair, ()))


class JoinedStrip:
    """One serialized backing input and a bank-fed pointwise residual add."""

    def __init__(self, ports, trace, dma, share_norm):
        self.ports = ports
        self.parent = trace["banks"]
        self.release = trace["normalize"][0]
        self.transfer = VECTOR_BYTES // dma
        self.norm_ends = trace["normalize"] if share_norm else []
        self.norm_duration = 12 * PANELS + 4
        ends, starts = defaultdict(list), defaultdict(list)
        for pair, start, end in trace["handoff"]:
            assert not ends[pair] or ends[pair][-1] <= start
            ends[pair].append(end)
            starts[pair].append(start)
        self.handoff = {pair: (starts[pair], ends[pair]) for pair in ends}
        self.bank_map = Calendar(ports)

    def advance_add(self, read_end):
        tick = read_end
        for end in self.norm_ends[bisect_right(self.norm_ends, tick):]:
            if tick < end - self.norm_duration:
                break
            tick = end
        return tick + 1

    def available(self, words, begin, end):
        for pair in {word // 2 for word in words}:
            starts, ends = self.handoff.get(pair, ((), ()))
            index = bisect_right(ends, begin)
            if index < len(starts) and starts[index] < end:
                return False
        return True

    def transfer_word(self, first, word, phase, limit):
        pair, lane = divmod(word, 2)
        banks = self.bank_map.vector(pair, lane)
        role = phase if self.ports.split else "shared"
        width = self.ports.width
        beats = [(offset, bank, min(width, amount - offset * width))
                 for bank, amount in banks.items()
                 for offset in range((amount + width - 1) // width)]
        duration = max(offset for offset, _, _ in beats) + 1
        for tick in range(first, limit - duration + 1):
            if all(self.parent.get((tick + offset, bank, role), 0) + amount <= width
                   for offset, bank, amount in beats):
                return tick + duration
        return None

    def group(self, words, release, begin, limit):
        # No overlapping peer bank transfers. For each load, the
        # backing link and shared SRAM write both have to complete.
        tick = begin
        for word in words:
            write = self.transfer_word(tick + self.transfer, word, "write", limit)
            if write is None:
                return None
            tick = write
        tick = max(tick, release)
        first_read = None
        for word in words:
            read = self.transfer_word(tick, word, "read", limit)
            if read is None:
                return None
            tick = self.advance_add(read)
            if tick > limit:
                return None
            if first_read is None:
                first_read = tick
        # Keep the entire group until its last word reaches the
        # add. This is a conservative reusable-buffer contract.
        if self.available(words, begin, tick):
            return tick, (begin, tick, words, first_read)
        return None

    def best_group(self, words, release, start, limit, overhead):
        best = None
        # Explore integer release decisions for this buffer. A
        # descriptor uses the same backing engine as the payload.
        for begin in range(start, limit):
            if best is not None and begin + len(words) * (self.transfer + 3) + overhead >= best[0]:
                break
            candidate = self.group(words, release, begin + overhead, limit)
            if candidate is not None and (best is None or candidate < best):
                best = candidate
        return best

    def complete(self, batch_words, earliest, overhead, limit):
        # Inside the equal 32 KiB envelope the 28 KiB inverse
        # workspace is private. The last eight words are shared.
        first = 2 * TILES
        options = list(combinations(range(first, first + STRIP_WORDS), batch_words))
        current = earliest
        groups = []
        for _ in range(STRIP_WORDS // batch_words):
            best = None
            for words in options:
                result = self.best_group(words, self.release, current,
                                         min(limit, best[0]) if best else limit, overhead)
                if result is not None and (best is None or result < best):
                    best = result
            if best is None:
                return None
            current, group = best
            groups.append(group)
        return dict(done=current, first=groups[0][3], groups=groups)


def finite_control():
    # The free bytes are equal at capture and read, but the
    # handoff in between makes it impossible to keep the value.
    words = (16, 17)
    assert free_of_handoff({8: [(4, 6)]}, words, 0, 4)
    assert free_of_handoff({8: [(4, 6)]}, words, 6, 8)
    assert not free_of_handoff({8: [(4, 6)]}, words, 0, 8)
    # Exhaustively check continuous slot status on short tick ranges.
    for a, b in combinations(range(8), 2):
        for x, y in combinations(range(8), 2):
            assert free_of_handoff({8: [(a, b)]}, words, x, y) == (
                not set(range(a, b)).intersection(range(x, y)))


def main():
    finite_control()
    source = SOURCE.read_bytes()
    profile = json.loads(source)
    batches, loads, _, _ = request_plan(1024, PANELS, 1, "weight-major/8", "horizontal32")
    assert all(count == TILES for count, _ in batches) and loads == 1536
    outputs = []
    for width, split, stripes in ((512, True, 2), (256, False, 1)):
        ports = Ports(4, width, split, stripes)
        for mode, pairs in (("alias", TILES), *(("queue", p) for p in range(1, HANDOFF_PAIRS + 1))):
            trace = dict(handoff=[], banks={}, normalize=[])
            parent = run(batches, mode, pairs, ports, record=trace)
            if mode == "alias" or pairs == HANDOFF_PAIRS:
                recorded = next(row for row in profile["records"]
                                if (row["width"], row["split"], row["stripes"], row["mode"], row["pairs"])
                                == (width, split, stripes, mode, pairs))
                assert all(recorded[k] == v for k, v in parent.items())
            for dma in (32, 128):
                for share_norm in (False, True):
                    peer = JoinedStrip(ports, trace, dma, share_norm)
                    for overhead in (0, 8):
                        # The serial post-parent placement always fits
                        # within the local horizon.
                        start = max(0, peer.release - 256)
                        horizon = parent["norm"] + 512
                        plans = {n: peer.complete(n, start, overhead, horizon) for n in (1, 2, 4, 8)}
                        assert all(result is not None for result in plans.values())
                        outputs.append(dict(width=width, split=split, stripes=stripes, mode=mode, pairs=pairs,
                                            dma=dma, overhead=overhead, shared_norm=share_norm,
                                            release=peer.release, parent=parent, plans=plans))
    print(json.dumps(dict(rhs_loads=loads, archive_sha256=sha256(source).hexdigest(),
                          records=outputs), separators=(",", ":")))



if __name__ == "__main__":
    main()
