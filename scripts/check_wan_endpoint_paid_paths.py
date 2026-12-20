"""Reprice already verified Wan action sets on one serial ingress calendar."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from wan_endpoint_projection_reuse import WINDOW_PROFILES, split_graph, timing
from wan_window_reader_calendar import FRAMES, RAW_FRAME, VECTOR, Job, Model, graph


ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "reports/statistics/2026-12-20-wan-endpoint-actions/result.json"
PARENT = ROOT / "reports/statistics/2026-12-20-wan-endpoint-projection/result.json"
BLOCKS = RAW_FRAME // (2 * 256)
WORD = 32
LANES = 32
N = 128
PACKED = ((RAW_FRAME // 2 + BLOCKS * 4 + WORD - 1) // WORD) * WORD
ENCODE = 2 * (RAW_FRAME // 2) // LANES
MERGE = BLOCKS * N // LANES
PLANE_ADD = RAW_FRAME // (2 * LANES)


class PaidCalendar(Model):
    """Keep the old allocation solver and price format work on actual data edges."""

    def __init__(self, jobs, price_kind, profile, paid, *, common_prefix=False, backing_shadow=False):
        cap, pitch, read = profile
        policy = "mixed" if price_kind == "direct8" and paid else "backing"
        super().__init__(jobs, pitch, cap, (PACKED,) * FRAMES, policy, read)
        self.by_name = {job.name: job for job in jobs}
        self.price_kind = price_kind
        self.paid = paid
        self.common_prefix = common_prefix
        self.backing_shadow = backing_shadow

    def transitions(self, state, time):
        admitted, done, _, _ = state
        deadline = admitted * self.pitch if admitted < FRAMES else float("inf")
        for after, end, action, peak, backing in super().transitions(state, time):
            if self.common_prefix and not self.backing_shadow and admitted == 0 and action == "arrive-backed":
                continue
            if self.backing_shadow and admitted == 0 and action == "arrive":
                continue
            if self.common_prefix and admitted == 1 and not done & 1 and action.startswith("arrive"):
                continue
            if self.backing_shadow and action in ("pack", "spill"):
                # Preserve the selected original in backing. The fallback
                # reads exactly that value and keeps the remaining input BF16.
                continue
            if self.paid and action == "pack":
                end += ENCODE - 9
            if action.startswith("arrive") or end <= deadline:
                yield after, end, action, peak, backing

    def dispatches(self, state, time, deadline, live):
        admitted, done, packed, _ = state
        for after, end, action, peak, backing in super().dispatches(state, time, deadline, live):
            if self.common_prefix and admitted == 1 and not done & 1 and action != self.jobs[0].name:
                continue
            if self.backing_shadow and action.startswith("direct-") and admitted < 3:
                continue
            job = self.by_name.get(action)
            if self.paid and job and job.frames:
                if action.startswith("endpoint-") or self.price_kind == "direct8":
                    end += MERGE + ENCODE * sum(not packed & (1 << frame) for frame in job.frames)
                elif action.startswith("plane-"):
                    end += MERGE + ENCODE + PLANE_ADD
            if end <= deadline:
                yield after, end, action, peak, backing


def route_jobs(name):
    if name == "wide":
        return graph("direct", False)
    if name in ("direct8", "common_direct"):
        jobs = [replace(job, math_ticks=job.math_ticks // 2) if job.frames else job
                for job in graph("direct", False)]
        if name == "common_direct":
            jobs[0] = replace(jobs[0], name="endpoint-0")
        return jobs
    if name in ("endpoint8", "common_endpoint"):
        return split_graph(VECTOR)
    if name == "plane8":
        return graph("winograd", False)
    if name == "backed_wide":
        endpoint = Job("endpoint-0", (0,), (), 1, BLOCKS, VECTOR)
        original = graph("direct", False)
        return [endpoint, *(replace(job, parents=tuple(i + 1 for i in job.parents)) for job in original)]
    raise ValueError(name)


def add_contrast(jobs):
    """Keep four normalized vectors live until the explicit contrast reader."""
    result_service = 256
    parents = tuple(i for i, job in enumerate(jobs) if job.receiver)
    assert len(parents) == 4
    producer = [replace(job, bytes_out=VECTOR, math_ticks=job.math_ticks + VECTOR // result_service)
                if job.receiver else job for job in jobs]
    vector_ticks = 4 * N // LANES + (len(parents) + 1) * VECTOR // result_service
    return [*producer, Job("contrast", (), parents, 0, vector_ticks, 0, True)]


def summary(cases, metric, availability, family, costs):
    regions = []
    for row in cases:
        contract = next(c for c in row[family] if (c["metric"], c["contract"]) == (metric, availability))
        fixed = {name: costs[name] for name in contract["always"] if costs[name] is not None}
        visible = {name: costs[name] for name in contract["always"] + contract["sometimes"] if costs[name] is not None}
        static = min(fixed.values(), default=None)
        oracle = min(visible.values(), default=None)
        regions.append(dict(call=row["call"], position=row["position"], static=static, oracle=oracle,
                            fastest_static=sorted(name for name, ticks in fixed.items() if ticks == static),
                            delta=static-oracle if static is not None and oracle is not None else None))
    return dict(metric=metric, availability=availability, family=family,
                no_certified_common=sum(r["static"] is None for r in regions),
                choices_differ=sum((r["delta"] or 0) > 0 for r in regions), regions=regions)


def run():
    prior_bytes = CASES.read_bytes()
    prior = json.loads(prior_bytes)
    parent = json.loads(PARENT.read_bytes())
    controls = timing()
    assert json.loads(json.dumps(controls)) == parent["timing"]
    rows = []
    for profile in WINDOW_PROFILES:
        for paid in (False, True):
            for metric in prior["limits"]:
                routes = {}
                for name in ("wide", "direct8", "plane8", "endpoint8", "common_direct", "common_endpoint", "backed_wide"):
                    base = "direct8" if name == "common_direct" else name
                    jobs = route_jobs(name)
                    if metric == "contrast":
                        jobs = add_contrast(jobs)
                    model = PaidCalendar(jobs, base, profile, paid,
                                         common_prefix=name.startswith("common_") or name == "backed_wide",
                                         backing_shadow=name == "backed_wide")
                    routes[name] = model.solve()
                combinations = []
                costs = {name: routes[name].get("finish") for name in prior["actions"]}
                causal = costs | {"direct8": routes["common_direct"].get("finish"),
                                  "endpoint8": routes["common_endpoint"].get("finish")}
                for family in ("summaries", "balanced_summaries"):
                    combinations.append(summary(prior["cases"], metric, "raw_retained", family, costs))
                    combinations.append(summary(prior["cases"], metric, "endpoint_only", family, causal))
                rows.append(dict(profile=profile, paid=paid, metric=metric, routes=routes, comparisons=combinations))
    return dict(prior_sha256=sha256(prior_bytes).hexdigest(), rows=rows,
                packet_bytes=PACKED, scale_encode_ticks=ENCODE, tap_merge_ticks=MERGE, plane_add_ticks=PLANE_ADD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n")
