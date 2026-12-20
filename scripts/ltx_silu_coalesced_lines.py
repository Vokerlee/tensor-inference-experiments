"""Price shared transaction lines for certified and exact LTX SiLU records."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path

from ltx_silu_order_format import PANEL, PROTOCOL, RAW, SLOPE_DENOMINATOR, TOLERANCE, divide, load_vectors, prepared, select


LINE = 256
DIRECTORY = 2
LANES = 32
PROFILES = ((8, 1536), (32, 1536), (32, 1792), (32, 2048))


@dataclass(frozen=True)
class Stream:
    time: int = 0
    packed: int = 0
    raw_records: int = 0
    decoding: int = 0
    events: tuple = ()
    mask: tuple = ()
    first_append: int | None = None


def step(stream, panel, mode, gap, passes):
    arrival = len(stream.mask) * gap
    pending = max(arrival, stream.time) + divide(passes * PANEL, LANES)
    events = (*stream.events, (arrival, RAW))
    mask = (*stream.mask, mode)
    if mode == 0:
        return replace(stream, time=pending + 1, raw_records=stream.raw_records + 1, events=events, mask=mask)

    append = pending + divide(2 * PANEL, LANES)
    end = stream.packed + panel.payload[mode]
    new_lines = divide(end, LINE) - divide(stream.packed, LINE)
    commits = end // LINE - stream.packed // LINE
    complete = append + 1 + commits
    if new_lines:
        events = (*events, (append, new_lines * LINE))
    events = (*events, (complete, -RAW))
    scratch_start = append if stream.first_append is None else stream.first_append
    return Stream(complete, end, stream.raw_records, stream.decoding + divide(PANEL, LANES),
                  events, mask, scratch_start)


def evaluate(stream, gap, capacity, external_scratch):
    last_arrival = 7 * gap
    writer_end = max(last_arrival, stream.time)
    events = (*stream.events, (last_arrival, RAW))
    resident_lines = divide(stream.packed, LINE)
    finished_lines = resident_lines
    if stream.packed:
        # Keep the format directory in the same logical stream. Its
        # extent pointer stays in the same task's control state.
        finished_lines = divide(stream.packed + DIRECTORY, LINE)
        if finished_lines > resident_lines:
            events = (*events, (writer_end, LINE))
        writer_end += 1 + finished_lines - stream.packed // LINE
        if external_scratch:
            events = (*events, (stream.first_append, LINE), (writer_end, -LINE))
    live = peak = 0
    for _, delta in sorted(events):
        live += delta
        peak = max(peak, live)
    if peak > capacity:
        return None
    bytes_held = RAW * (stream.raw_records + 1) + finished_lines * LINE
    assert live == bytes_held
    end = writer_end + finished_lines + stream.raw_records + 1 + stream.decoding + divide(8 * PANEL * 3, LANES)
    return dict(ticks=end, peak=peak, stored=bytes_held, mask=stream.mask, packed_bytes=stream.packed,
                packed_lines=finished_lines)


def schedule(panels, gap, capacity, eps, policy, scratch, *, oracle=False):
    passes = 0 if policy == "exact" else 4 if policy == "shared" else 8
    modes = (0, 1) if policy == "exact" else range(4)
    best = None

    def choose(stream, loss):
        nonlocal best
        i = len(stream.mask)
        if i == len(panels):
            value = evaluate(stream, gap, capacity, scratch)
            if value is not None and (best is None or value["ticks"] < best["ticks"]):
                best = value
            return
        panel = panels[i]
        options = []
        for mode in modes:
            if mode == 1 and panel.payload[mode] >= RAW:
                continue
            updated = tuple(a + q[mode] for a, q in zip(loss, panel.charges, strict=True))
            if any(q * eps * TOLERANCE**2 > panel.budget * SLOPE_DENOMINATOR**2 for q in updated):
                continue
            new = step(stream, panel, mode, gap, passes)
            row = evaluate(new, gap, capacity, scratch)
            if row:
                options.append((row, new, updated))
        remaining_exact = RAW * (8 - i)
        reserved = RAW * stream.raw_records + divide(stream.packed, LINE) * LINE
        if reserved + remaining_exact > capacity:
            options.sort(key=lambda x: (x[0]["stored"], RAW * x[1].raw_records + x[1].packed,
                                        x[0]["ticks"], x[0]["peak"]))
        else:
            options.sort(key=lambda x: (x[0]["ticks"], x[0]["peak"], x[0]["stored"]))
        for _, after, charge in options if oracle else options[:1]:
            choose(after, charge)

    choose(Stream(), (0, 0, 0))
    if best is not None:
        rms = tuple(sqrt(fsum(panel.actual[i][mode] for panel, mode in zip(panels, best["mask"], strict=True))
                         / (8 * PANEL)) for i in range(3))
        assert max(rms) <= 1 / TOLERANCE + 1e-12
        best["rms"] = rms
    return best


def line_control():
    """Verify that a record crossing a boundary needs one new open line."""
    data = bytes(range(129)) + bytes(range(129)) + bytes(range(65)) + b"\x00\x00"
    moves = [data[i:i+LINE] for i in range(0, len(data), LINE)]
    stream = b"".join(moves)
    assert len(moves) == 2 and stream[129:258] == bytes(range(129))
    assert stream[-DIRECTORY:] == b"\x00\x00"
    return dict(lengths=[129, 129, 65, DIRECTORY], lines=len(moves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    settings = json.loads(protocol_bytes)
    fixtures = list(settings["fixtures"].values())
    eps = settings["epsilon_denominator"]
    rows = []
    seen = set()
    for keys, values in load_vectors(settings):
        panels = prepared(values, settings, fixtures)
        source = tuple(keys[:2])
        exhaustive = source not in seen
        seen.add(source)
        outcomes = []
        for gap, cap in PROFILES:
            physical = LINE, gap, LANES, cap
            modes = {
                "wide": select(panels, physical, eps, "raw"),
                "exact_isolated": select(panels, physical, eps, "exact"),
                "shared_isolated": select(panels, physical, eps, "shared_reserve"),
                "exact_packed": schedule(panels, gap, cap, eps, "exact", False),
                "shared_packed": schedule(panels, gap, cap, eps, "shared", False),
                "shared_external": schedule(panels, gap, cap, eps, "shared", True),
                "shared_costly": schedule(panels, gap, cap, eps, "costly", False),
            }
            if exhaustive:
                modes["shared_oracle"] = schedule(panels, gap, cap, eps, "shared", False, oracle=True)
                modes["exact_oracle"] = schedule(panels, gap, cap, eps, "exact", False, oracle=True)
                modes["external_oracle"] = schedule(panels, gap, cap, eps, "shared", True, oracle=True)
                if modes["shared_external"]:
                    assert modes["external_oracle"]["ticks"] <= modes["shared_external"]["ticks"]
                for label in ("shared", "exact"):
                    if modes[label + "_packed"]:
                        # A partial directory can later share an existing
                        # line, so the oracle deliberately uses no time
                        # pruning from incomplete projected schedules.
                        assert modes[label + "_oracle"]["ticks"] <= modes[label + "_packed"]["ticks"]
            outcomes.append(modes)
        exact_bytes = sum(min(RAW, panel.payload[1]) for panel in panels)
        exact_floor = min(8 * RAW, RAW + LINE * divide(exact_bytes + DIRECTORY, LINE))
        rows.append(dict(labels=keys, profiles=outcomes, exact_compact_floor=exact_floor))
    assert len(rows) == 320 and len(seen) == 4
    for i, profile in enumerate(PROFILES):
        print(profile, {key: sum(row["profiles"][i].get(key) is not None for row in rows)
                        for key in rows[0]["profiles"][i]})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", protocol_sha256=sha256(protocol_bytes).hexdigest(),
                                          profiles=PROFILES, control=line_control(),
                                          minimum_fast_shared=8 * RAW - LINE, rows=rows),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
