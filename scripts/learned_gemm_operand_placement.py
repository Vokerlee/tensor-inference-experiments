"""Replay a learned GEMM mask with two placements of the same encoding."""

import argparse
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, previous
from learned_column_observer_inputs import PROTOCOL as CAPTURE_PROTOCOL, ROOT, captured, checked


PROTOCOL = ROOT / "data/learned-gemm-operand-placement-20261216/protocol.json"
WIDE = 512
NARROW = 256
BLOCKS = 3


def sources():
    spec = json.loads(PROTOCOL.read_bytes())
    native = json.loads(CAPTURE_PROTOCOL.read_bytes())
    assert native["physical_k"] * 2 == WIDE
    fixture = captured(native)
    with ZipFile(io.BytesIO(checked(spec["certificate_archive"], spec["certificate_sha256"]))) as archive:
        rows = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    cases = {(row["row"], row["mask"]): row for row in rows if row["bits"] == 8}
    return spec, fixture, cases


def admissions(spec, epsilon, row_ids, cases):
    k = spec["tolerance_denominator"]
    masks = {}
    for row in row_ids:
        allowed = [mask for mask in range(1, 1 << BLOCKS)
                   if 4 * k**4 * cases[row, mask]["upper"]["uniform_power"]
                   <= (4 * k*k - 1) * (epsilon + cases[row, mask]["reference_lower"])]
        masks[row] = max((0, *allowed), key=lambda mask: (mask.bit_count(), -mask))
    return masks


def settings(spec, masks):
    ranked = sorted(masks, key=lambda row: (masks[row].bit_count(), row))
    count = spec["replay"]["tiles_per_input_pattern"]
    for (cohort, first), raw, port in product(spec["cohort_start"].items(), spec["raw_slots"],
                                               spec["prepared_ports"]):
        rows = ranked[first:first + count]
        assert len(rows) == count
        setup = dict(cohort=cohort, rows=rows, raw_slots=raw, prepared_slots=spec["prepared_slots"], port=port)
        yield setup | dict(mode="wide", observer=0), [0] * count
        for mode, ticks in product(("early", "late"), spec["observer_ticks"]):
            yield setup | dict(mode=mode, observer=ticks), [masks[row] for row in rows]


def ticks_for(size, throughput):
    return -(-size // throughput)


def issue(program, ready, receiver, local):
    transfer = program.token("F", ready)
    start = program.add("issue_start", 0, (transfer, program.last.get("matrix"),
                                          previous(program.matrix_returns, local["partial_slots"])))
    program.matrix_starts.append(start)
    matrix = program.add("matrix", local["matrix"], (start,), server="matrix")
    partial = program.add("partial_return", local["partial_return"], (matrix,), server="result_port")
    fold = program.add("accumulate", local["accumulate"], (partial, receiver), server="reduce")
    program.matrix_returns.append(fold)
    return start, fold


def prepare_row(program, mask, setup, local, raw, decision):
    wide_store = setup["mode"] != "early"
    gate = program.add("prepared_reserve", 0, (raw, previous(program.prepared_ends, setup["prepared_slots"])))
    writes = []
    for j in range(BLOCKS):
        packed = not wide_store and bool(mask & (1 << j))
        copied = program.add("raw_copy", ticks_for(WIDE, local["raw_port"]),
                             (gate, decision if not wide_store else None,
                              program.last.get("prepared_write")), server="raw_port")
        payload = program.add("cast_early", local["cast"], (copied,), server="cast") if packed else copied
        size = NARROW if packed else WIDE
        writes.append(program.add("prepared_write", ticks_for(size, setup["port"]), (payload,),
                                  server="prepared_write"))
    done = program.add("raw_release", 0, (writes[-1], decision))
    program.input_ends.append(done)
    program.input_leases.append((raw, done))
    return gate, writes


def consume_row(program, mask, setup, local, prepared, writes, decision):
    old_receiver = previous(program.faces, local["receiver_slots"])
    receiver = program.add("receiver_reserve", 0, () if old_receiver is None else old_receiver)
    reads = []
    for j, write in enumerate(writes):
        narrow = bool(mask & (1 << j))
        late = narrow and setup["mode"] == "late"
        if late:
            credit = previous(program.staged, local["cast_slots"])
            read = program.add("prepared_read", ticks_for(WIDE, setup["port"]), (decision, write, credit),
                               server="prepared_read")
            convert = program.add("cast_late", local["cast"], (read,), server="cast")
            launch = program.add("input_ready", 0, (convert, previous(program.matrix_starts, local["lhs_slots"])))
            start, fold = issue(program, launch, receiver, local)
            program.staged.append(start)
            reads.append(read)
            continue
        for _ in range(1 if narrow else 2):
            credit = previous(program.matrix_starts, local["lhs_slots"])
            read = program.add("prepared_read", ticks_for(NARROW, setup["port"]), (decision, write, credit),
                               server="prepared_read")
            _, fold = issue(program, read, receiver, local)
            reads.append(read)
    program.prepared_ends.append(reads[-1])
    program.prepared_leases.append((prepared, reads[-1]))
    norm = program.add("rms", local["rms"], (fold,), server="rms")
    result = program.add("normalize", local["normalize"], (norm,), server="normalize")
    out = program.return_vector(result)
    program.release(receiver, [out])
    program.faces.append((out,))


def compile_stream(setup, masks, spec):
    p = Program()
    local = spec["service"]
    count = spec["replay"]["tile_count"]
    for i in range(count):
        mask = masks[i % len(masks)]
        raw = p.add("read", ticks_for(BLOCKS * WIDE, local["raw_port"]),
                    (previous(p.input_ends, setup["raw_slots"]),), server="input")
        decision = None
        if setup["observer"]:
            scan = p.add("scan", ticks_for(BLOCKS * WIDE, local["raw_port"]), (raw,), server="raw_port")
            decision = p.add("observe", setup["observer"], (scan,), server="observe")
        gate, writes = prepare_row(p, mask, setup, local, raw, decision)
        consume_row(p, mask, setup, local, gate, writes, decision)
        p.tile_boundaries.append(len(p.events))
    return p


def record(setup, masks, spec):
    p = compile_stream(setup, masks, spec)
    replay = spec["replay"]
    ticks = replay["token_ticks"]
    cycle = solve(p, replay["tiles_per_input_pattern"], ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in replay["calendars"]:
        ends, _, _ = evaluate(p, calendar, ticks, lending=True)
        witness = find(p, ends, replay, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(upper=None if upper is None else encode(upper), witness=witness,
                                   final=ends[p.faces[-1][-1]])
    return dict(setup=setup, masks=masks, cycle=cycle, schedules=schedules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    spec, (_, _, _, epsilon, info), cases = sources()
    masks = admissions(spec, epsilon, info["selected"], cases)
    rows = [record(setup, group, spec) for setup, group in settings(spec, masks)]
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"masks": list(masks.items()), "cases": rows}).encode(), mtime=0))
    print(json.dumps({"rows": len(masks), "graphs": len(rows)}))


if __name__ == "__main__":
    main()
