"""Append charged vector and matrix consumers to the SDXL cohort calendars."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from sdxl_groupnorm_cohort import (
    CHUNK, CohortCalendar, DEPENDENCY, PACKED_WORD, PANEL, SOURCE_CHANNELS, TILE, replay,
)
from sdxl_shortcut_layer_calendar import PARTIAL_WORD, WEIGHT_BLOCK


ARCHIVE = Path("reports/statistics/2026-12-20-sdxl-row-cohort/result.json.gz")
SHAPE_KEYS = ("emit", "early", "placement", "backing", "prepare", "shortcut_first", "early_shortcut")
OUTPUT_BYTES = CHUNK * 2 * PACKED_WORD
PROJECTED_BYTES = CHUNK * PACKED_WORD


class CompositionCalendar(CohortCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        ready = [finished[i] for i, task in enumerate(self.tasks) if task[2] == "next_store"]
        assert len(ready) == TILE // CHUNK and ready == sorted(ready)
        self.markers["next_ready"] = ready


class Receiver:
    """One backing-read slot with either a pointwise kernel or a BF16 projection."""

    def __init__(self, kind, order):
        self.kind = kind
        self.order = order
        self.matrix_issue = 0
        self.last = None
        self.pending = []

    def reservation(self, argument, result):
        if self.order == "bulk":
            # The complete-tile barrier below permits reuse of source
            # memory. Include full input, projection scratch and output.
            mini_buffers = 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK
            return max(argument, TILE * 2 * PACKED_WORD + mini_buffers), max(
                result, TILE * (PARTIAL_WORD + PACKED_WORD) + 2 * CHUNK * PARTIAL_WORD)
        if self.kind == "matrix":
            return argument + OUTPUT_BYTES, result + CHUNK * PARTIAL_WORD + PROJECTED_BYTES
        return argument, result + OUTPUT_BYTES

    def release(self, cal, array, roots):
        if self.order != "stream":
            self.pending.extend(roots)
        else:
            self.consume(cal, array, roots, None)

    def finish(self, cal, array):
        if self.order == "bulk":
            self.consume_bulk(cal, array)
        elif self.pending:
            self.consume(cal, array, self.pending, self.pending[-1])
        assert self.last is not None
        assert cal.bytes["next_reload"] == TILE * 2 * PACKED_WORD
        expected_output = PROJECTED_BYTES if self.kind == "matrix" else OUTPUT_BYTES
        assert cal.bytes["next_store"] == TILE // CHUNK * expected_output

    def consume_bulk(self, cal, array):
        assert len(self.pending) == TILE // CHUNK
        first = cal.join(*range(len(cal.tasks)))
        reload = cal.add("dma", TILE * 2 * PACKED_WORD, "next_reload", first)
        stage = cal.add("argument", TILE * 2 * PACKED_WORD, "next_matrix_stage", reload)
        committed = []
        array.contract(2 * PANEL, PANEL, TILE, stage, completed_parts=committed)
        self.matrix_issue += 2 * TILE * PACKED_WORD
        for stripe in committed[0]:
            self.last = cal.add("dma", PROJECTED_BYTES, "next_store", stripe, self.last)

    def consume(self, cal, array, roots, fence):
        for root in roots:
            reload = cal.add("dma", OUTPUT_BYTES, "next_reload", root, fence, self.last)
            if self.kind == "vector":
                stage = cal.add("result", OUTPUT_BYTES, "next_vector_stage", reload)
                ready = cal.add("vector", OUTPUT_BYTES, "next_silu", stage, ticks=CHUNK * 2 * 4)
                write = cal.add("result", OUTPUT_BYTES, "next_vector_write", ready)
                self.last = cal.add("dma", OUTPUT_BYTES, "next_store", write)
            else:
                stage = cal.add("argument", OUTPUT_BYTES, "next_matrix_stage", reload)
                done = array.contract(2 * PANEL, PANEL, CHUNK, stage)
                self.matrix_issue += 2 * PROJECTED_BYTES
                self.last = cal.add("dma", PROJECTED_BYTES, "next_store", done)
                # The next producer group may use Projection's working
                # scratch only after this receiver's result leaves it.
                array.retired = cal.join(array.retired, self.last)


def capture(schedule):
    events = schedule["events"]
    return dict(policy=schedule["policy"], stats=events["second_stats"], source=events["output_ready"],
                receiver=events["next_ready"], finish=schedule["finish"],
                service=schedule["service_by_resource"], digest=schedule["completions_sha256"])


def run(dma, cap, kind):
    archived_bytes = ARCHIVE.read_bytes()
    dependency_bytes = DEPENDENCY.read_bytes()
    cut, = (row for row in json.loads(dependency_bytes)["cases"] if row["k"] == SOURCE_CHANNELS)
    contract = next(row for row in cut["contracts"] if row["order"] == "channel_first")
    profile = next(row for row in json.loads(gzip.decompress(archived_bytes))
                   if (row["dma"], row["cap_mib"]) == (dma, cap))
    assert sha256(dependency_bytes).hexdigest() == profile["dependency_sha256"]
    rows = []
    for source in profile["records"]:
        knobs = {key: source[key] for key in SHAPE_KEYS}
        assert replay(contract, dma, cap << 20, **knobs) == source
        orders = ("stream", "defer", "bulk") if kind == "matrix" else ("stream", "defer")
        for order in orders:
            receiver = Receiver(kind, order)
            row = replay(contract, dma, cap << 20, **knobs, receiver=receiver, calendar_type=CompositionCalendar)
            if row is None:
                rows.append(dict(**knobs, order=order, feasible=False))
            else:
                peak = dict(argument=row["arg_peak"], result=row["result_peak"])
                rows.append(dict(**knobs, order=order, peak=peak, feasible=True,
                                 schedules=[capture(schedule) for schedule in row["schedules"]]))
    return dict(dma=dma, cap=cap, consumer=kind, source_sha256=sha256(archived_bytes).hexdigest(), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--receiver", choices=("vector", "matrix"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.dma, args.cap_mib, args.receiver), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
