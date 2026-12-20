"""Screen one guarded action on three distinct matrix/vector dependencies."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from grn_aligned_tail import (
    ARCHIVE, FORMATS, HEAD, HEAD_BYTES, ISSUE, LINE, PICKS, RAW, ROOT, WIDE_PAIR, AlignedTail, rounded,
)
from grn_guarded_port_window import AGGRESSIVE
from grn_shared_producer_service import K, LANES, TAIL_BYTES


PV = ROOT / "reports/statistics/2026-12-20-attention-runtime-certificate/result.json"
SDXL = ROOT / "reports/statistics/2026-12-20-sdxl-reader-credit-delivery/result.json"
CAPS = (49_152, 49_408)
OUTPUTS = ("first_full", "finish")


@dataclass(frozen=True)
class Admission:
    certified_route: bool
    observable: bool
    state: int
    capacity: int
    worst_refusal_delay: int

    def failures(self):
        return [
            name for name, failed in (
                ("quality", not self.certified_route),
                ("observation", not self.observable),
                ("capacity", self.state > self.capacity),
                ("refusal_deadline", self.worst_refusal_delay > 0),
            ) if failed
        ]


class EndpointReplay(AlignedTail):
    """Keep the original paid datapath and allow a declared initial issue."""

    def __init__(self, packets, plan, switch, roots, busy, forced):
        super().__init__(packets, plan, switch, roots, charge=True, copied=False)
        self.busy = busy
        self.forced = forced
        self.decision = None

    def pending_projection_wait(self, tick):
        return max(0, self.port_ready - tick - HEAD // self.lanes)

    def start_receiver(self, tick):
        initial = self.last_source_tick == tick
        if initial:
            assert not self.port_ready
            self.port_ready = tick + self.busy
        saved = self.scalar_ready
        if initial and self.forced:
            # Relax only the old pre-root *admission*, not the root's
            # availability during encoding or downstream execution.
            self.scalar_ready = float("inf")
        try:
            super().start_receiver(tick)
        finally:
            self.scalar_ready = saved

    def finish_vector(self, tick):
        if self.vector[1] == "encode" and self.decision is None:
            self.decision = tick - self.last_source_tick
        super().finish_vector(tick)


def measure(block, plan, switch, roots, busy, *, forced=False):
    packets = [block["records"][i]["choices"][kind] for i, kind in enumerate(plan)]
    packets.extend([RAW] * (len(PICKS) - len(plan)))
    replay = EndpointReplay(packets, plan, switch, roots, busy, forced)
    result = replay.execute()
    return dict(plan=plan, decision=replay.decision,
                window=result["scalar_ready"] - result["last_source_tick"],
                **{name: result[name] for name in (*OUTPUTS, "physical_peak", "committed")})


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def grn_prediction(roots, switch, busy, cap):
    # The prefix norm has completed by the end of source production.
    root_window = ceil_div(16, roots) + ceil_div(K - HEAD, roots) + 1
    prep = ceil_div(HEAD, LANES)
    projection_and_certificate_reads = (2 * HEAD_BYTES + 2 * WIDE_PAIR) // LINE
    certificate_work = ceil_div(128 + 5 * 128, LANES)
    # Rejecting discards the provisional pair and skips the record write.
    # The early context switch is also already paid in the raw suffix.
    decision = (max(prep, busy) + 4 * ISSUE + switch + projection_and_certificate_reads + certificate_work)
    raw_ready = root_window + switch
    peak = len(PICKS) * (HEAD_BYTES + TAIL_BYTES) + rounded(WIDE_PAIR)
    return Admission(True, True, peak, cap, max(root_window, decision) - raw_ready), decision


def grn_test(archive):
    cases = []
    # The same two-int8 recipe certifies on calibration block 0 and
    # refuses on held blocks 1 and 2. Timing predictions see no labels.
    for roots, switch, busy in product((2, 3, 4), (0, 8), (0, 23, 24)):
        rows = []
        for block in archive["blocks"]:
            raw = measure(block, (), switch, roots, busy)
            forced = measure(block, (AGGRESSIVE,), switch, roots, busy, forced=True)
            window = ceil_div(16, roots) + ceil_div(K - HEAD, roots) + 1
            assert raw["window"] == forced["window"] == window
            assert busy <= window
            accepted = forced["committed"] == [AGGRESSIVE]
            assert forced["committed"] == [block["records"][0]["choices"][AGGRESSIVE][1]]
            static = [raw]
            for kind in (*FORMATS, "all"):
                for count in (1, 2):
                    static.append(measure(block, (kind,) * count, switch, roots, busy))
            rows.append((raw, forced, accepted, static))
        for cap in CAPS:
            gate, decision = grn_prediction(roots, switch, busy, cap)
            outcomes = []
            for index, (raw, forced, accepted, static) in enumerate(rows):
                deltas = {key: forced[key] - raw[key] for key in OUTPUTS}
                if not accepted:
                    assert forced["decision"] == decision
                    assert all(value == gate.worst_refusal_delay for value in deltas.values())
                assert forced["physical_peak"] <= gate.state
                fixed = min((row for row in static if row["physical_peak"] <= cap
                             and all(row[name] <= raw[name] for name in OUTPUTS)),
                            key=lambda row: (row["finish"], row["first_full"], row["physical_peak"], row["plan"]))
                selected = raw if gate.failures() else forced
                outcomes.append(dict(block=index, accepted=accepted, exact=raw, forced=forced,
                                     fixed=fixed, delta=deltas, selected=selected["finish"],
                                     protects_outputs=all(selected[key] <= raw[key] for key in OUTPUTS),
                                     wins_static=selected["finish"] < fixed["finish"]))
            cases.append(dict(roots=roots, switch=switch, busy=busy, cap=cap,
                              excludes=gate.failures(), prediction=decision, outcomes=outcomes))
    return cases


def controls(pv, sdxl):
    p_cases = []
    for row in pv["results"]:
        service = row["service"]["shared"]
        gate = Admission(True, service["earliest_choice"] <= row["fixed_gate"]
                         and not row["v"]["missing_descriptor_rows"], service["moment_bytes"],
                         service["remaining_source_bytes"], 0)
        p_cases.append(dict(head=row["head"], pair=row["pair"], excludes=gate.failures()))
    # Exact late binding in each fixture if declared independently, and
    # one policy asked to protect the common static deadline in all four.
    s_cases = {}
    for fixture, row in sdxl["cases"].items():
        observer = row["trials"]["sideband"]
        gate = Admission(True, observer["visible"], observer["resident"]["result_peak"], 2**21,
                         observer["backing"]["finish"] - row["best_common"]["finish"])
        s_cases[fixture] = dict(excludes=gate.failures())
    return dict(pv=p_cases, sdxl=s_cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grn, pv, sdxl = (path.read_bytes() for path in (ARCHIVE, PV, SDXL))
    report = dict(sources={key: sha256(value).hexdigest() for key, value in
                           (("grn", grn), ("pv", pv), ("sdxl", sdxl))},
                  calibration=controls(json.loads(pv), json.loads(sdxl)),
                  grn=grn_test(json.loads(gzip.decompress(grn))))
    args.output.write_text(json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
