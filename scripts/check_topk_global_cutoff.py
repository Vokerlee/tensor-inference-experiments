"""Check whether timely cutoff information changes the global top-five schedule."""

import argparse
from hashlib import sha256
import heapq
import json
from pathlib import Path

import numpy as np

from topk_feedback_calendar import PROFILES, complete, gallery_rows, packet_trace, ranked, stream_trace
from topk_feedback_contract import BEAT, ENTRY, K, PACKET, Rank, Work, make_codes, reference


PROFILE = PROFILES["paced_split"]
MODES = ("eager_lane", "eager_packet", "bounded", "prefix_cutoff", "paid_prefix", "free_cutoff", "paid_cutoff")


def boundary_trace(scores, codes, oracle_cutoff=None):
    """Use a K-code heap and bounded exact states, with no copy of the input packet."""
    retained = []
    packets = []
    for first in range(0, len(scores), PACKET):
        last = min(len(scores), first + PACKET)
        previous = {i for _, i, _ in retained}
        work = Work()

        def entries():
            yield from retained
            for i in range(first, last):
                yield float(scores[i]), i, int(codes[i])

        kth = min(heapq.nlargest(K, (c for _, _, c in entries())))
        cutoff = kth if oracle_cutoff is None else max(kth, oracle_cutoff)
        higher, boundary = [], []
        # The second pass can keep up to K exact cutoff contenders while
        # copying at most K winners above the cutoff into fixed entries.
        for score, index, code in entries():
            if code > cutoff:
                higher.append((score, index, code))
            elif code == cutoff:
                entry = Rank(score, index, code, work, True)
                if len(boundary) < K:
                    heapq.heappush(boundary, entry)
                else:
                    heapq.heappushpop(boundary, entry)
        old = len(retained)
        # The count of higher candidates can be obtained from the code
        # heap, so the exact boundary heap need retain only the final room.
        # Charge any extra comparisons performed by this bounded version.
        selected = heapq.nlargest(K - len(higher), boundary)
        retained = higher + [(r.score, r.index, r.code) for r in selected]
        assert len(retained) <= K and 3 * K * (ENTRY + 1) + K <= BEAT
        packets.append(dict(size=last - first, exact=[work.exact_comparisons], rebuild=0,
                            state=sum(i not in previous for _, i, _ in retained),
                            code_ops=2 * (last - first + old)))
    return packets, [retained]


def run_one(scores, codes=None):
    if codes is None:
        codes = make_codes(scores)
    kth = min(heapq.nlargest(K, map(int, codes)))
    hits = np.cumsum(codes >= kth)
    known_at = int(np.flatnonzero(hits >= K)[0]) // PACKET
    streams = dict(eager_lane=stream_trace(scores, codes, guarded=False, partitions=1),
                   eager_packet=packet_trace(scores, codes, partitions=1),
                   bounded=stream_trace(scores, codes, guarded=True, partitions=1),
                   prefix_cutoff=boundary_trace(scores, codes), free_cutoff=boundary_trace(scores, codes, kth))
    timings, extras = {}, {}
    target = reference(scores, range(len(scores)))
    for name, (packets, retained) in streams.items():
        result, compares, reads = ranked(retained, "all")
        assert result == target
        originals = {i: np.float32(value).view(np.uint32) for value, i, _ in retained[0]}
        assert all(originals[i] == scores[i].view(np.uint32) for i in result)
        optimistic = [{k: v for k, v in packet.items() if k != "code_ops"} for packet in packets]
        timings[name] = complete(optimistic, [compares, reads], PROFILE, overlap=True, two_lanes=False)
        if name == "prefix_cutoff":
            timings["paid_prefix"] = complete(packets, [compares, reads], PROFILE, overlap=True, two_lanes=False)
        extras[name] = dict(exact=sum(sum(packet["exact"]) + packet["rebuild"] for packet in packets) + compares,
                            writes=sum(p["state"] for p in packets), last_exact=compares)
        if name == "free_cutoff":
            # Bill one serial tick to latch the hypothetical cutoff when the
            # stream starts. The code metadata operation and compulsory write
            # are otherwise the same as in the paired packet model.
            paid = [dict(packet) for packet in packets]
            first = paid[0]
            code = (first["code_ops"] + PROFILE[1] - 1) // PROFILE[1]
            state = (first["state"] + PROFILE[2] - 1) // PROFILE[2]
            first["rebuild"] = max(code, *first["exact"], 1, state) + 1 - first["exact"][0]
            timings["paid_cutoff"] = complete(paid, [compares, reads], PROFILE, overlap=True, two_lanes=False)
    return dict(timing=timings, work=extras, first_certificate_packet=known_at, cutoff=kth,
                total_cutoff_records=int(np.count_nonzero(codes == kth)), higher_records=int(np.count_nonzero(codes > kth)))


def summarize(rows):
    def baseline(row):
        eager = [row["timing"][mode] for mode in ("eager_lane", "eager_packet")]
        return min(case["result_tick"] for case in eager), any(case["no_backpressure"] for case in eager)

    records = {}
    for mode in MODES:
        times = [r["timing"][mode] for r in rows]
        difference = [baseline(row)[0] - t["result_tick"] for row, t in zip(rows, times, strict=True)]
        paced = [min((r["timing"][m]["result_tick"] for m in ("eager_lane", "eager_packet")
                      if r["timing"][m]["no_backpressure"]), default=None) for r in rows]
        records[mode] = dict(wins=sum(delta > 0 for delta in difference), total_delta=sum(difference),
                             min_delta=min(difference), max_delta=max(difference),
                             keeps_pace=sum(t["no_backpressure"] for t in times),
                             restores_pace=sum(t["no_backpressure"] and bound is None
                                               for bound, t in zip(paced, times, strict=True)),
                             faster_paced=sum(t["no_backpressure"] and bound is not None and t["result_tick"] < bound
                                              for bound, t in zip(paced, times, strict=True)))
    records["prefix_vs_free"] = dict(same_tick=sum(r["timing"]["free_cutoff"]["result_tick"] ==
                                                   r["timing"]["prefix_cutoff"]["result_tick"] for r in rows),
                                     free_faster=sum(r["timing"]["free_cutoff"]["result_tick"] <
                                                     r["timing"]["prefix_cutoff"]["result_tick"] for r in rows))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", type=Path)
    group.add_argument("--gallery", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gallery:
        digest, unit = gallery_rows(trace=run_one)
    else:
        with np.load(args.capture, allow_pickle=False) as archive:
            logits = archive["logits"]
        assert logits.shape[1] == 1000 and logits.dtype == np.float32 and np.isfinite(logits).all()
        unit = [run_one(values) for values in logits]
        digest = sha256(args.capture.read_bytes()).hexdigest()
    flat = run_one(np.linspace(0.001, 0.1, 2000 if args.gallery else 1000, dtype=np.float32),
                   np.zeros(2000 if args.gallery else 1000, dtype=np.int8))
    args.output.write_text(json.dumps(dict(profile=PROFILE, capture_sha256=digest, records=unit, flat=flat,
                                           summary=summarize(unit)), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
