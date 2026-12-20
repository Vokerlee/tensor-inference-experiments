"""Price shared result access and compare exact retention with result-backed raw BF16."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from gradient_streamed_landing import (
    ARENA, RAW_BYTES, ROOT, Calendar, exact_source, independent_source,
    make_calendar, prepare,
)


PARENT = ROOT / "reports/statistics/2026-12-20-gradient-streamed-landing/result.json"
RESULT_RATES = (256, 128, 64, 32, 16)
BACKING_RATE = 4


class TracedCalendar(Calendar):
    """Recover a critical chain including the realized same-port order."""

    trace_native_chain = True

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        result["critical_chain_ticks"] = self.critical_chain_ticks
        assert sum(self.critical_chain_ticks.values()) == result["finish"]
        return result

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        if not self.trace_native_chain:
            return
        by_resource = defaultdict(list)
        for i, (resource, duration, _, _) in enumerate(self.tasks):
            if duration:
                for port in dict.fromkeys((resource, *self.exclusive_accesses.get(i, ()))):
                    by_resource[port].append(i)
        previous = defaultdict(list)
        for jobs in by_resource.values():
            jobs.sort(key=started.__getitem__)
            for earlier, later in zip(jobs, jobs[1:]):
                previous[later].append(earlier)
        endpoint = max(range(len(self.tasks)), key=finished.__getitem__)
        chain_ticks = Counter()
        while True:
            _, duration, kind, deps = self.tasks[endpoint]
            if duration:
                chain_ticks[kind] += duration
            if started[endpoint] == 0:
                break
            ancestors = [*deps, *previous[endpoint]]
            ancestor = next((p for p in ancestors if p is not None and finished[p] == started[endpoint]), None)
            assert ancestor is not None, (kind, started[endpoint])
            endpoint = ancestor
        self.critical_chain_ticks = dict(chain_ticks)


def exercise(source, prior):
    prepared = prepare(source)
    matched = (
        (traversal, packed, slots, placement)
        for traversal in ("K-major", "row-major")
        for slots in (1, 2)
        for packed, placement in ((True, "slab"), (False, "prefix"),
                                  (False, "suffix"), (False, "interleaved"))
    )
    variants = [(*variant, port) for variant in matched
                for port in (("dma",) if variant[1] else ("dma", "result"))]
    profiles = []
    for rate in RESULT_RATES:
        cases = []
        for traversal, packed, slots, placement, port in variants:
            row = make_calendar(source, prepared, traversal, BACKING_RATE, packed, slots, placement,
                                result_rate=rate, spill_port=port, calendar_type=TracedCalendar)
            stored = 2 * 1024**2
            feedback = row["bytes"]["fc2_result"] if traversal == "K-major" else 0
            provisioned_result = (row["bytes"]["gradient_return"] + row["bytes"]["fc2_result"] + feedback
                                  + (RAW_BYTES * row["spill_count"] if port == "result" else 0))
            assert provisioned_result <= stored and row["peak"] <= ARENA
            row.update(spill_port=port, result_storage_bound=provisioned_result)
            cases.append(row)
        if rate == 256:
            reference = {(row["traversal"], row["packed"], row["slots"], row["placement"]): row
                         for row in prior if row["backing_rate"] == BACKING_RATE}
            for row in cases:
                if row["spill_port"] == "dma":
                    old = reference[row["traversal"], row["packed"], row["slots"], row["placement"]]
                    for key in ("finish", "peak", "completions_sha256"):
                        assert row[key] == old[key]
        groups = {
            "packed": [row for row in cases if row["packed"]],
            "dma_raw": [row for row in cases if not row["packed"] and row["spill_port"] == "dma"],
            "result_raw": [row for row in cases if row["spill_port"] == "result"],
        }
        best = {key: min(rows, key=lambda row: (row["finish"], row["peak"])) for key, rows in groups.items()}
        profiles.append(dict(result_rate=rate, best=best, candidates=cases))
        print(rate, {key: (row["finish"], row["peak"], row["spill_count"],
                           row["service_by_resource"]["result"]) for key, row in best.items()})
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    reference = json.loads(prior)
    case = reference["cohorts"][0]
    primary, capture = exact_source([case["offset"]])
    independent, transfer = independent_source()
    output = dict(status="complete", source_reference_sha256=sha256(prior).hexdigest(),
                  backing_rate=BACKING_RATE, capture=capture, transfer=transfer,
                  primary=exercise(primary[0], case["cases"]),
                  independent=exercise(independent, reference["transfer"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
