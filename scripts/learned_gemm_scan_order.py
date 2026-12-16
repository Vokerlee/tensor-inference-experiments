"""Reorder scans and copies of learned GEMM operands on the same raw port."""

import argparse
from copy import copy
from fractions import Fraction
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program
from learned_column_observer_inputs import ROOT, checked
from learned_gemm_operand_placement import (
    BLOCKS, WIDE, PROTOCOL as PLACEMENT, compile_stream, consume_row, prepare_row, ticks_for,
)


PROTOCOL = ROOT / "data/learned-gemm-scan-order-20261216/protocol.json"


def sources():
    study = json.loads(PROTOCOL.read_bytes())
    spec = json.loads(PLACEMENT.read_bytes())
    payload = checked(study["placement_archive"], study["placement_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        prior = json.loads(archive.read("audit.json"))
    controls = [row for row in prior["details"] if row["setup"]["raw_slots"] == study["raw_slots"]]
    return study, spec, controls


def acquire(p, i, setup, local):
    raw_slots = setup["raw_slots"]
    prior = p.input_ends[i - raw_slots] if i >= raw_slots else None
    raw_time = ticks_for(BLOCKS * WIDE, local["raw_port"])
    raw = p.add("read", raw_time, (prior,), server="input")
    scan = p.add("scan", raw_time, (raw,), server="raw_port")
    decision = p.add("observe", setup["observer"], (scan,), server="observe")
    return raw, decision


def compile_interleaved(setup, masks, spec, order):
    assert setup["raw_slots"] == 2 and setup["mode"] in ("early", "late")
    p = Program()
    local = spec["service"]
    count = spec["replay"]["tile_count"]
    assert count % 2 == 0
    pending = {}
    if order == "rolling":
        pending[0] = acquire(p, 0, setup, local)
    for i in range(count):
        if order == "paired" and i % 2 == 0:
            for j in (i, i + 1):
                pending[j] = acquire(p, j, setup, local)
        if order == "rolling" and i + 1 < count:
            pending[i + 1] = acquire(p, i + 1, setup, local)
        raw, decision = pending.pop(i)
        mask = masks[i % len(masks)]
        gate, writes = prepare_row(p, mask, setup, local, raw, decision)
        consume_row(p, mask, setup, local, gate, writes, decision)
        p.tile_boundaries.append(len(p.events))
    assert not pending
    return p


def program_for(setup, masks, spec, order):
    if order == "serial":
        return compile_stream(setup, masks, spec)
    return compile_interleaved(setup, masks, spec, order)


def timing(spec, study):
    full = spec["replay"]
    tail = study["excluded_tail_rows"]
    assert tail % full["tiles_per_input_pattern"] == 0
    base = full | {"tile_count": full["tile_count"] - tail}
    live = full | {"tail_guards_tiles": [n for n in full["tail_guards_tiles"] if n >= tail]}
    return base, live


def analysis_prefix(p, base):
    prefix = copy(p)
    prefix.tile_boundaries = p.tile_boundaries[:base["tile_count"] + 1]
    return prefix


def record(setup, masks, spec, study, order):
    p = program_for(setup, masks, spec, order)
    base, live = timing(spec, study)
    ticks = base["token_ticks"]
    cycle = solve(analysis_prefix(p, base), base["tiles_per_input_pattern"], ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in live["calendars"]:
        ends, _, _ = evaluate(p, calendar, ticks, lending=True)
        witness = find(p, ends, live, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = {"upper": None if upper is None else encode(upper), "witness": witness,
                               "final": ends[p.faces[-1][-1]]}
    return {"setup": setup, "masks": masks, "order": order, "cycle": cycle, "schedules": schedules}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    study, spec, controls = sources()
    rows = [record(row["setup"], row["masks"], spec, study, order) for row in controls
            if row["setup"]["mode"] in ("early", "late") for order in study["orders"]]
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(json.dumps({"cases": rows}).encode(), mtime=0))
    print(json.dumps({"graphs": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
