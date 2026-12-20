"""Price full-line FP16/INT8 feedback at both saved SANA checkpoints."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from compare_feedback_slot_addressing import ARCHIVE, GEOMETRY, LINE, QUOTA, RATES, SECTOR
from residual_k_service_calendar import Shape
from sana_cohort_qkv_release import ChainedCalendar, ChainedProjection, actor, phased_tail, realize_fit
from sana_feedback_resource_sensitivity import FEEDBACK


GROUP = 128
CUTOFF = 900_000


def group_bytes(narrow, metadata):
    units = 2*GROUP - narrow
    payload = (units + 3) // 4 * LINE
    scale = LINE if narrow else 0
    if metadata == "fused":
        return payload + LINE
    return payload + scale + (LINE if metadata == "separate" else 0)


class PackedCalendar(ChainedCalendar):
    def __init__(self, counts, metadata, price, selector):
        super().__init__(QUOTA, narrow=True)
        self.counts = counts
        self.metadata = metadata
        self.selector = selector
        self.price = price
        self.coordinate = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super(ChainedCalendar, self).add
        if kind not in FEEDBACK:
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        assert not self.external_words and amount == GROUP * LINE and resource == "result"
        phase, panel, group = self.coordinate
        writing = kind == "fp32_write"
        cut = phase if writing else phase - 1
        narrow = self.counts[cut][panel][group]
        if self.selector and writing:
            # One fused flag/address step per context, paid on the vector
            # path. It does not supply a certified flag.
            selected = add("vector", 0, "select_feedback_width", *dependencies, ticks=GROUP * self.selector)
            dependencies = (selected,)
        written = group_bytes(narrow, self.metadata)
        cost = written // SECTOR + (GROUP - narrow)
        if writing and narrow and self.price:
            prepared = add("vector", 0, "encode_feedback", *dependencies, ticks=self.price * narrow)
            dependencies = (prepared,)
        stored = add("result", written, kind, *dependencies, ticks=cost)
        if not writing and narrow and self.price:
            return add("vector", 0, "decode_feedback", stored, ticks=narrow)
        return stored


class PackedProjection(ChainedProjection):
    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        assert first % GROUP == 0 and last - first == GROUP
        group = (first % self.plan["rows"]) // GROUP
        self.cal.coordinate = (start_k // self.plan["span"], panel, group)
        return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                             reuse_weights=reuse_weights)


def evaluate(shape, raw, tail, counts, metadata, price, selector, early, capacity):
    totals = [sum(group_bytes(n, metadata) for panel in cut for n in panel) for cut in counts]
    original = raw.rows * shape.panels * SECTOR
    # Reserve data for all groups of the larger checkpoint. A 512 B scale
    # and data assembly line plus a 512 B raw vector are reused between
    # logically adjacent groups. The baseline uses no extra assembly.
    scratch = 2 * LINE if max(totals) != original or metadata != "static" else 0
    reservation = raw.result_bytes - original + max(totals) + scratch
    feedback = sum(totals) * 2 * (shape.rows // raw.rows)
    room = capacity - QUOTA * shape.panels * SECTOR
    if reservation > room:
        return None
    fit = replace(raw, result_bytes=reservation, feedback_bytes=feedback), None, 0
    old = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early, tail,
                      PackedCalendar(counts, metadata, price, selector), PackedProjection,
                      recycle=early and reservation < room - shape.panels * SECTOR)
    best = min((row for row in old["schedules"] if row["first_qkv_tile"] <= CUTOFF),
               key=lambda row: row["qk_export"], default=None)
    return dict(counts=counts, bytes_per_checkpoint=totals, codec_scratch=scratch,
                feedback_reservation=reservation, price=price, metadata=metadata, selector=selector, early=early,
                retained=old["retained"], best=best, schedules=old["schedules"],
                traffic=old["traffic"])


def counts_for(patterns):
    return [[[int(np.count_nonzero(row & (2 >> index))) for row in panel]
             for panel in patterns] for index in range(2)]


def static_counts(pattern, groups):
    return counts_for([[np.full(GROUP, mode) for _ in range(groups)] for mode in pattern])


def repeated_oracle(patterns, groups):
    # This is a feasibility probe, replaying the recorded choices on a
    # repeated workload. It gives the same row order to both checkpoints.
    values = np.asarray(patterns)
    repeated = np.resize(values, (groups, GROUP, values.shape[1]))
    return counts_for(repeated.transpose(2, 0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    formats = json.loads(args.formats.read_bytes())
    cohort, resource = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY)]
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    groups = raw.rows // GROUP
    capacity = cohort["capacity"]
    tail = phased_tail(shape, cohort["receivers"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))

    stable = formats["controls"][-1]
    count_points = [row for row in stable["frontier"] if not any(
        other["n8"] >= row["n8"] and other["n16"] >= row["n16"] and
        (other["n8"], other["n16"]) != (row["n8"], row["n16"])
        for other in stable["frontier"])]
    options = [
        dict(label="fp16", counts=static_counts([0] * shape.panels, groups), metadata="static", selector=0),
        dict(label="int8_physical_only", counts=static_counts([3] * shape.panels, groups), metadata="static", selector=0),
        dict(label="row_oracle", counts=repeated_oracle(formats["oracle"]["patterns"], groups),
             metadata="separate", selector=1),
        dict(label="row_oracle_compact", counts=repeated_oracle(formats["oracle"]["patterns"], groups),
             metadata="fused", selector=1),
        dict(label="row_oracle_free_selector", counts=repeated_oracle(formats["oracle"]["patterns"], groups),
             metadata="fused", selector=0),
    ]
    options.extend(dict(label=f"static_{record['n8']}_{record['n16']}",
                        counts=static_counts(record["pattern"], groups), metadata="static", selector=0,
                        representative=record["pattern"]) for record in count_points)
    cases = []
    for option in options:
        prices = (0, 2, 3) if option["label"] == "int8_physical_only" else (2, 3)
        for price in prices:
            for early in (False, True):
                row = evaluate(shape, raw, tail, option["counts"], option["metadata"], price,
                               option["selector"], early, capacity)
                if row is not None:
                    cases.append(dict(label=option["label"], pattern=option.get("representative"), **row))
    for case in cases:
        winner = case["best"]
        print(case["label"], case["price"], case["early"], case["feedback_reservation"],
              case["retained"], None if winner is None else (winner["first_qkv_tile"], winner["qk_export"]),
              flush=True)
    old = next(c for c in cohort["cases"] if c["label"] == "paid_512" and c["recycle"] and
               c["quota"] == QUOTA)
    matching = next(c for c in cases if c["label"] == "fp16" and c["early"])
    assert old["schedules"] == matching["schedules"]
    data = dict(formats_sha256=sha256(args.formats.read_bytes()).hexdigest(),
                cutoff=CUTOFF, capacity=capacity, static_count_points=count_points, cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
