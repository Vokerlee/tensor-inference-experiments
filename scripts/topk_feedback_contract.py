"""Replay exact late top-k queries on archived model logits and a shared INT8 view."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import heapq
from itertools import islice
import json
from pathlib import Path

import numpy as np


K = 5
BEAT = 256
ENTRY = 6  # A uint16 class index and the exact FP32 score.
PACKET = 128
FORMAT_STEP = 0.25


@dataclass
class Work:
    comparisons: int = 0
    exact_comparisons: int = 0

    def snapshot(self):
        return [self.comparisons, self.exact_comparisons]


@dataclass
class Rank:
    score: float
    index: int
    code: int
    work: Work
    use_code: bool

    def __lt__(self, other):
        self.work.comparisons += 1
        if self.use_code and self.code != other.code:
            return self.code < other.code
        self.work.exact_comparisons += 1
        return (self.score, -self.index) < (other.score, -other.index)


def reference(scores, indices):
    return sorted(indices, key=lambda i: (-scores[i], i))[:K]


def make_codes(scores):
    return np.clip(np.rint(scores.astype(np.float64) / FORMAT_STEP), -128, 127).astype(np.int8)


class ExactStream:
    def __init__(self, partitions, *, use_code):
        self.heaps = [[] for _ in range(partitions)]
        self.work = Work()
        self.use_code = use_code

    def feed(self, group, code, score, index):
        item = Rank(score, index, code, self.work, self.use_code)
        heap = self.heaps[group]
        if len(heap) < K:
            heapq.heappush(heap, item)
        else:
            heapq.heappushpop(heap, item)

    def state(self):
        return sum(map(len, self.heaps))

    def result(self):
        return [sorted(heap, reverse=True) for heap in self.heaps]


class CoarseStream:
    def __init__(self, partitions):
        self.heaps = [[] for _ in range(partitions)]
        self.rows = [{} for _ in range(partitions)]
        self.work = Work()

    def feed(self, group, code, score, index, *, limit=None):
        heap = self.heaps[group]
        rows = self.rows[group]
        if len(heap) < K:
            heapq.heappush(heap, code)
        elif code < heap[0]:
            return True
        elif code > heap[0]:
            old = heapq.heapreplace(heap, code)
            if heap[0] > old:
                del rows[old]
        if limit is not None and self.state() == limit:
            return False
        rows.setdefault(code, []).append((score, index))
        return True

    def state(self):
        return sum(len(items) for bucket in self.rows for items in bucket.values())

    def result(self):
        result = []
        for bucket in self.rows:
            better = sorted(bucket, reverse=True)
            selected = []
            for code in better:
                pool = [Rank(score, index, code, self.work, True) for score, index in bucket[code]]
                # Refine only the occupied buckets that intersect the ordered output.
                selected.extend(heapq.nlargest(K - len(selected), pool))
            result.append(selected)
        return result


class BoundedStream:
    def __init__(self, partitions):
        self.deferred = CoarseStream(partitions)
        self.exact = ExactStream(partitions, use_code=True)
        self.work = self.exact.work = self.deferred.work
        self.limit = (BEAT - K * partitions * (1 + ENTRY)) // ENTRY
        self.fallback_at = None
        self.rebuild_comparisons = None

    def feed(self, group, code, score, index):
        if self.fallback_at is None:
            if self.deferred.feed(group, code, score, index, limit=self.limit):
                return
            self.fallback_at = index
            before = self.work.exact_comparisons
            for cohort, buckets in enumerate(self.deferred.rows):
                for key, entries in buckets.items():
                    for value, lane in entries:
                        self.exact.feed(cohort, key, value, lane)
                buckets.clear()
            self.rebuild_comparisons = self.work.exact_comparisons - before
        self.exact.feed(group, code, score, index)

    def state(self):
        if self.fallback_at is None:
            return self.deferred.state()
        return self.exact.state()

    def result(self):
        if self.fallback_at is None:
            return self.deferred.result()
        return self.exact.result()


def compare(scores, codes, partitions):
    cases = {
        "exact": ExactStream(partitions, use_code=False),
        "code_first": ExactStream(partitions, use_code=True),
        "deferred": CoarseStream(partitions),
        "bounded": BoundedStream(partitions),
    }
    states = {name: 0 for name in cases}
    packets = {name: [] for name in cases}
    for i, (score, code) in enumerate(zip(scores, codes, strict=True)):
        for name, case in cases.items():
            case.feed(i % partitions, int(code), float(score), i)
            states[name] = max(states[name], case.state())
            if (i + 1) % PACKET == 0 or i + 1 == len(scores):
                packets[name].append(case.work.snapshot())
    expected = [reference(scores, range(g, len(scores), partitions)) for g in range(partitions)]
    common_expected = reference(scores, range(len(scores)))
    results = {}
    for name, case in cases.items():
        before = case.work.snapshot()
        compact = case.state()
        produced = case.result()
        # Include the post-reveal merge when the consumer asks for all classes.
        words = [[v.index for v in group] for group in produced]
        assert words == expected
        merged = (list(islice(heapq.merge(*produced, reverse=True), K))
                  if partitions > 1 else produced[0])
        assert [v.index for v in merged] == common_expected
        assert all(np.float32(entry.score).view(np.uint32) == scores[entry.index].view(np.uint32)
                   for group in produced for entry in group)
        # Shared code data is live in every case. Give code-first the grant that it
        # can reread codes for resident entries and charge deferred K code thresholds.
        peak = ENTRY * states[name] + (K * partitions if name == "deferred" else 0)
        if name == "bounded":
            peak = ENTRY * states[name] + K * partitions * (1 + ENTRY)
            assert peak <= BEAT
        after = case.work.snapshot()
        results[name] = dict(peak_exact_records=states[name], eligible_records_at_end=compact,
                             peak_selection_bytes=peak, peak_selection_beats=(peak + BEAT - 1) // BEAT,
                             arrival_comparisons=before, final_candidate_comparisons=[
                                 a - b for a, b in zip(after, before, strict=True)
                             ], arrival_packet_counter=packets[name])
        if name == "bounded":
            results[name].update(fallback_at=case.fallback_at, rebuild_exact_comparisons=case.rebuild_comparisons)
    # Code-only scoring is an explicit incomplete-information control.
    code_only = [reference(codes.astype(np.int16), range(g, len(scores), partitions))
                 for g in range(partitions)]
    return dict(cases=results, code_only_wrong_routes=sum(a != b for a, b in zip(code_only, expected, strict=True)),
                code_only_wrong_global=reference(codes.astype(np.int16), range(len(scores))) != common_expected)


def self_check():
    a = np.array([4.90, 4.88, 4.87, 4.86, 4.82, 4.78, 4.77, -0.0, 0.0], dtype=np.float32)
    b = a.copy()
    b[[4, 5]] = b[[5, 4]]
    assert np.array_equal(make_codes(a), make_codes(b))
    assert reference(a, range(len(a))) != reference(b, range(len(b)))
    for row in (a, b):
        compare(row, make_codes(row), 1)
        compare(row, make_codes(row), 2)
    ties = np.array([1.0, -0.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    compare(ties, make_codes(ties), 1)


def flat_control(width):
    # All scores fall in one cell. The late route can depend on exact ties.
    row = np.linspace(0.001, 0.1, width, dtype=np.float32)
    return {str(partitions): compare(row, make_codes(row), partitions) for partitions in (1, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    self_check()
    with np.load(args.capture, allow_pickle=False) as archive:
        logits = archive["logits"]
        labels = archive["labels"]
    assert logits.dtype == np.float32 and logits.ndim == 2 and logits.shape[1] == 1000
    assert len(labels) == len(logits) and np.isfinite(logits).all()
    results = []
    for row in logits:
        codes = make_codes(row)
        results.append({str(partitions): compare(row, codes, partitions) for partitions in (1, 2)})
    report = dict(capture_sha256=sha256(args.capture.read_bytes()).hexdigest(), shape=list(logits.shape),
                  k=K, step=FORMAT_STEP, entry_bytes=ENTRY, beat_bytes=BEAT, packet_lanes=PACKET,
                  mandatory_code_bytes=len(logits[0]), flat_control=flat_control(len(logits[0])), rows=results)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
