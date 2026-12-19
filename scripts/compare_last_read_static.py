"""Find static optima on a small DAG and size an archived FIFO handoff."""

import json
from dataclasses import dataclass
from itertools import permutations, product

from audit_ltx_streamed_inverse_service import request_plan
from replay_inverse_pair_reuse import timeline


@dataclass(frozen=True)
class Job:
    name: str
    unit: str
    duration: int
    release: int = 0


def optimum(jobs, precedence):
    """Enumerate all resource orders, evaluating each at its earliest starts."""
    best = None
    for order in permutations(jobs):
        starts, available = {}, {}
        for job in order:
            incoming = precedence.get(job.name, ())
            if any(parent not in starts for parent, _ in incoming):
                break
            bounds = [starts[parent] + lag for parent, lag in incoming]
            start = max(job.release, available.get(job.unit, 0), *bounds)
            starts[job.name] = start
            available[job.unit] = start + job.duration
        else:
            finish = max(available.values())
            if best is None or finish < best["finish"]:
                best = dict(finish=finish, starts=starts)
    assert best is not None
    return best


def graph(*, separate, release_at_read, branch, allocation):
    jobs = [
        Job("normalize", "vector", 5),
        Job("update", "update" if separate else "vector", 2),
        Job("gemm", "matrix", 5),
        Job("join", "vector", 1),
    ]
    edges = {
        "update": [],
        "gemm": [("update", 2)],
        "join": [("gemm", 5), ("normalize", 5)],
    }
    if allocation != "extra-slot":
        edges["update"].append(("normalize", 1 if release_at_read else 5))
    if branch:
        jobs.append(Job("branch", "branch", 2, release=3))
        edges["join"].append(("branch", 2))
        if allocation == "snapshot":
            jobs.append(Job("snapshot", "copy", 1))
            edges["update"].append(("snapshot", 1))
            edges["branch"] = [("snapshot", 1)]
        elif allocation == "alias":
            edges["update"].append(("branch", 1))
    result = optimum(jobs, edges)
    return dict(result, extra_vectors=int(allocation != "alias"))


def separate_queue_peak():
    batches, _, _, _ = request_plan(1024, 8, 1, "weight-major/8", "horizontal32")
    summary, events = timeline(batches, reuse=False, include_commits=True)
    in_use, peak = 0, 0
    queue_events = [(tick, 1 if kind == "commit" else -1)
                    for _, _, kind, tick in events if kind != "open"]
    for _, delta in sorted(queue_events):
        in_use += delta
        assert in_use >= 0
        peak = max(peak, in_use)
    assert in_use == 0
    return dict(
        queue_pairs=peak,
        independently_addressed_bytes=8 * 7 * 512 + peak * 2 * 512,
        norm=summary["norm"],
    )


def main():
    cases = {}
    for separate, early, branch in product((False, True), repeat=3):
        policies = ("alias", "extra-slot", "snapshot") if branch else ("alias", "extra-slot")
        for allocation in policies:
            result = graph(separate=separate, release_at_read=early,
                           branch=branch, allocation=allocation)
            cases[separate, early, branch, allocation] = result
    for separate, early, expected in ((True, True, 9), (True, False, 13),
                                      (False, True, 13), (False, False, 13)):
        assert cases[separate, early, False, "alias"]["finish"] == expected
    assert cases[True, True, True, "alias"]["finish"] == 12
    assert cases[True, True, True, "snapshot"]["finish"] == 9
    print(json.dumps(dict(queue=separate_queue_peak(), graphs=[
        dict(separate=separate, early=early, branch=branch, allocation=allocation, **result)
        for (separate, early, branch, allocation), result in cases.items()
    ]), indent=4))


if __name__ == "__main__":
    main()
