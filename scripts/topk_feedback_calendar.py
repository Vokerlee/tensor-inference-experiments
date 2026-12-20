"""Price bounded rank retention against eager streams on a common packet calendar."""

import argparse
from hashlib import sha256
import heapq
import json
from pathlib import Path

import numpy as np

from topk_feedback_contract import (
    BoundedStream, ExactStream, K, PACKET, Rank, Work, make_codes, reference,
)


PROFILES = {
    # (minimum source interval, code lanes/tick, state entries/tick, shared state/code port)
    "tight_shared": (2, 32, 4, True),
    "tight_split": (2, 128, 8, False),
    "paced_split": (24, 128, 8, False),
    "slow_split": (48, 128, 8, False),
}
REQUESTS = ("even", "odd", "all")


def ceildiv(n, d):
    return (n + d - 1) // d


def ranked(groups, request):
    if request != "all":
        groups = [groups[REQUESTS.index(request)]]
    work = Work()
    rows = [Rank(score, index, code, work, True) for group in groups for score, index, code in group]
    return [v.index for v in heapq.nlargest(K, rows)], work.exact_comparisons, len(rows)


def active(case):
    if isinstance(case, BoundedStream) and case.fallback_at is None:
        return [[(score, index, code) for code, values in bucket.items() for score, index in values]
                for bucket in case.deferred.rows]
    exact = case if isinstance(case, ExactStream) else case.exact
    return [[(item.score, item.index, item.code) for item in heap] for heap in exact.heaps]


def stream_trace(scores, codes, *, guarded, partitions=2):
    case = BoundedStream(partitions) if guarded else ExactStream(partitions, use_code=True)
    packets = []
    exact = [0] * partitions
    rebuild = 0
    writes = 0
    for i, (score, code) in enumerate(zip(scores, codes, strict=True)):
        group = i % partitions
        old_work = case.work.exact_comparisons
        old_count = case.state()
        case.feed(group, int(code), float(score), i)
        transition = guarded and case.fallback_at == i
        if transition:
            # Price one read and up to one heap write per incoming companion.
            # The maximum includes candidates pruned by the triggering code.
            writes += 2 * old_count
            rebuild += case.rebuild_comparisons
        exact[group] += case.work.exact_comparisons - old_work - (case.rebuild_comparisons if transition else 0)
        if guarded and case.fallback_at is None:
            current_bucket = case.deferred.rows[group].get(int(code), ())
            writes += bool(current_bucket and current_bucket[-1][1] == i)
        else:
            heaps = case.exact.heaps if guarded else case.heaps
            writes += any(item.index == i for item in heaps[group])
        if (i + 1) % PACKET == 0 or i + 1 == len(scores):
            packets.append(dict(size=i % PACKET + 1, exact=exact, rebuild=rebuild, state=writes))
            exact, rebuild, writes = [0] * partitions, 0, 0
    return packets, active(case)


def packet_trace(scores, codes, *, partitions=2):
    # The current input packet is already in the common staging reservation.
    # Choose the exact top-five per support locally before committing its winners.
    groups = [[] for _ in range(partitions)]
    packets = []
    for start in range(0, len(scores), PACKET):
        stop = min(start + PACKET, len(scores))
        counts = []
        writes = 0
        for group in range(partitions):
            incoming = [(float(scores[i]), i, int(codes[i])) for i in range(start + group, stop, partitions)]
            old = {index for _, index, _ in groups[group]}
            work = Work()
            candidates = groups[group] + incoming
            cut = min(heapq.nlargest(K, (c for _, _, c in candidates)))
            rows = [Rank(x, i, c, work, True) for x, i, c in candidates if c >= cut]
            accepted = heapq.nlargest(K, rows)
            writes += sum(v.index not in old for v in accepted)
            groups[group] = [(v.score, v.index, v.code) for v in accepted]
            counts.append(work.exact_comparisons)
        packets.append(dict(size=stop - start, exact=counts, rebuild=0, state=writes))
    return packets, groups


def complete(packets, tail, profile, *, overlap, two_lanes):
    cadence, code_lanes, state_rate, shared = profile
    start, ready, unstalled, blocking = 0, 0, True, 0
    for p in packets:
        code = ceildiv(p.get("code_ops", p["size"]), code_lanes)
        exact = (max(p["exact"]) if two_lanes else sum(p["exact"])) + p["rebuild"]
        state = ceildiv(p["state"], state_rate)
        port = 1 + state if shared else max(1, state)
        # One 256 B narrow write per producer packet, state transfers separate
        # only in the split profile. Compare optimistic within-packet overlap
        # to a service model that serializes code, comparisons and bank activity.
        duration = p.get("pre_scan", 0) + (max(code, exact, port) if overlap else code + exact + port)
        unstalled &= duration <= cadence
        blocking += max(0, duration - cadence)
        ready = start + duration
        start = max(start + cadence, ready)
    post_compare, post_reads = tail
    return dict(result_tick=ready + post_compare + ceildiv(post_reads, state_rate) + 1,
                arrival_tick=ready, no_backpressure=unstalled, stall_ticks=blocking)


def checked_trace(scores, codes=None):
    if codes is None:
        codes = make_codes(scores)
    traces = {
        "eager_lane": stream_trace(scores, codes, guarded=False),
        "eager_packet": packet_trace(scores, codes),
        "bounded": stream_trace(scores, codes, guarded=True),
    }
    output = {}
    for mode, (packets, groups) in traces.items():
        tails = {}
        for request in REQUESTS:
            indices, comparisons, reads = ranked(groups, request)
            universe = (range(len(scores)) if request == "all"
                        else range(REQUESTS.index(request), len(scores), 2))
            assert indices == reference(scores, universe)
            for i in indices:
                archived = next(value for group in groups for value, j, _ in group if j == i)
                assert np.float32(archived).view(np.uint32) == scores[i].view(np.uint32)
            tails[request] = [comparisons, reads]
        output[mode] = dict(packets=packets, tails=tails)
    return output


def scenarios(trace):
    out = {}
    for name, profile in PROFILES.items():
        for overlap in (False, True):
            for two_lanes in (False, True):
                label = f"{name}/{'overlap' if overlap else 'serial'}/{1 + two_lanes}"
                out[label] = {
                    request: {mode: complete(data["packets"], data["tails"][request], profile,
                                             overlap=overlap, two_lanes=two_lanes)
                              for mode, data in trace.items()}
                    for request in REQUESTS
                }
    return out


def summarize(traces):
    ledger = {}
    for trace in traces:
        for label, requests in scenarios(trace).items():
            profile = ledger.setdefault(label, {})
            for request, results in requests.items():
                eager = min(results["eager_lane"]["result_tick"], results["eager_packet"]["result_tick"])
                best_fixed_paced = [results[name] for name in ("eager_lane", "eager_packet")
                                    if results[name]["no_backpressure"]]
                bounded = results["bounded"]
                delta = eager - bounded["result_tick"]
                counts = profile.setdefault(request, dict(wins=0, ties=0, losses=0,
                                                           faster_paced=0, restores_pace=0, eager_paced=0,
                                                           bounded_paced=0, min_delta=delta, max_delta=delta))
                counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
                counts["min_delta"] = min(counts["min_delta"], delta)
                counts["max_delta"] = max(counts["max_delta"], delta)
                counts["eager_paced"] += bool(best_fixed_paced)
                counts["bounded_paced"] += bounded["no_backpressure"]
                if bounded["no_backpressure"]:
                    if best_fixed_paced:
                        counts["faster_paced"] += bounded["result_tick"] < min(
                            r["result_tick"] for r in best_fixed_paced
                        )
                    else:
                        counts["restores_pace"] += 1
    return ledger


def smoke():
    p = [dict(size=128, exact=[5, 1], rebuild=3, state=8)]
    profile = (2, 32, 4, True)
    assert complete(p, [2, 6], profile, overlap=False, two_lanes=False) == dict(
        result_tick=21, arrival_tick=16, no_backpressure=False, stall_ticks=14)
    assert complete(p, [2, 6], profile, overlap=True, two_lanes=True) == dict(
        result_tick=13, arrival_tick=8, no_backpressure=False, stall_ticks=6)


def gallery_rows(trace=checked_trace):
    from compare_attention_task_receiver import DATA, normalized, queries, vote

    manifest_path = DATA / "task-evidence.json"
    manifest = json.loads(manifest_path.read_bytes())
    path = DATA / "gallery.npz"
    assert sha256(path.read_bytes()).hexdigest() == manifest["gallery_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        gallery = archive["features"].astype(np.float64)
        labels = archive["labels"]
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    records = []
    for query in queries(manifest):
        exact = gallery @ normalized(query["split_reference"])
        scores = exact.astype(np.float32)
        ids = reference(scores, range(len(scores)))
        assert ids == query["reference_neighbors"][0]
        assert vote(labels[ids]) == query["reference_prediction"]
        assert np.isfinite(scores).all() and (abs(scores) <= 1).all()
        # The cosine-score interval is known before arrival. Use a fixed
        # power-of-two Q7 scale and check that native ordering survives FP32.
        codes = np.clip(np.rint(scores.astype(np.float64) * 128), -128, 127).astype(np.int8)
        records.append(trace(scores, codes))
    assert len(records) == manifest["queries"]
    return sha256(manifest_path.read_bytes()).hexdigest(), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--capture", type=Path)
    inputs.add_argument("--gallery", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    smoke()
    if args.gallery:
        digest, rows = gallery_rows()
        width = 2000
    else:
        with np.load(args.capture, allow_pickle=False) as archive:
            logits = archive["logits"]
        assert logits.shape[1] == 1000 and logits.dtype == np.float32 and np.isfinite(logits).all()
        rows = [checked_trace(row) for row in logits]
        digest = sha256(args.capture.read_bytes()).hexdigest()
        width = logits.shape[1]
    flat = checked_trace(np.linspace(0.001, 0.1, width, dtype=np.float32))
    report = dict(capture_sha256=digest, width=width,
                  profiles=PROFILES, records=rows, flat=flat,
                  summary=summarize(rows), flat_scenarios=scenarios(flat))
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
