"""Audit byte-identical LTX codes and address reuse under early overwrite."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ltx_rms_prefix import nearest
from ltx_native_silu_order import (
    CAPTURE, CHANNELS, FIXTURE_PROTOCOL, LEVELS, PANEL, PROTOCOL, ROOT, carrier, load_calls, round_bf16,
)


LINE = 32
RAW_LINES = 2 * PANEL // LINE
CODES = (1 + PANEL + LINE - 1) // LINE
SCRATCH = 2 * LINE
MASK = (0, 2, 2, 2, 2, 2, 2, 0)
ARCHIVE = ROOT / "reports/statistics/2026-12-20-ltx-native-silu-order/result.json"
LIMIT = 12_000


def native_codes(words, grid_bits):
    grid = 1 << grid_bits
    raw = words.astype(np.float64)
    lattice = [int(x * grid) for x in raw]
    assert all(v / grid == x for v, x in zip(lattice, raw, strict=True))
    _, levels, decoded = carrier(lattice, LEVELS[1], grid)
    scale_units = levels[1] << 9
    header = scale_units.bit_length() - 1 - grid_bits
    assert -128 <= header <= 127 and scale_units & (scale_units - 1) == 0
    code_table = {value: index for index, value in enumerate(levels)}
    codes = bytes(code_table[abs(y)] | (128 if x < 0 else 0)
                  for x, y in zip(lattice, decoded, strict=True))
    return bytes((header + 128,)) + codes, lattice, decoded


def transcode(words, grid_bits):
    """Treat the panel as byte-addressed raw words, then overwrite its prefix."""
    expected, lattice, decoded = native_codes(words, grid_bits)
    original = (words.astype(np.float32).view(np.uint32) >> 16).astype("<u2")
    slot = bytearray(original.tobytes())
    staging = bytearray(expected[:1])
    offset = 0
    grid = 1 << grid_bits
    scale = 1 << (expected[0] - 128 + grid_bits)
    code_table = {i * (scale >> 9): code for code, i in enumerate(LEVELS[1])}
    levels = sorted(code_table)
    for begin in range(0, len(slot), LINE):
        copy = np.frombuffer(bytes(slot[begin:begin + LINE]), dtype="<u2").astype(np.uint32)
        values = (copy << 16).view(np.float32)
        for value in values:
            x = int(float(value) * grid)
            q = nearest(levels, abs(x))
            staging.append(code_table[q] | (128 if x < 0 else 0))
            if len(staging) == LINE:
                assert offset + LINE <= begin + LINE
                slot[offset:offset + LINE] = staging
                offset += LINE
                staging.clear()
    if staging:
        slot[offset:offset + LINE] = staging + bytes(LINE - len(staging))
    assert slot[:len(expected)] == expected
    stored_scale = 1 << (slot[0] - 128 + grid_bits)
    unpacked = [(-1 if code & 128 else 1) * LEVELS[1][code & 127] * (stored_scale >> 9)
                for code in slot[1:1 + PANEL]]
    assert unpacked == decoded
    return expected, lattice, decoded


def verify_rows(archive, settings, grid_bits):
    witnesses, counts = [], []
    for resolution in (128, 256):
        data, digests = load_calls(resolution, (0, 1, 2, 3))
        assert archive["archives"][str(resolution)] == digests
        for spec in settings["calls"]:
            prior = next(r for r in archive["results"] if r["resolution"] == resolution
                         and r["cut"] == spec["name"])
            assert prior["valid_native_reference"]
            assert prior["fixed_oracle"]["mask"] == list(MASK[:-1])
            count = len(prior["rows"])
            assert prior["fixed_oracle"]["rows"] == count
            first, *rest = [data[i][1] for i in spec["sources"]]
            rows = first if not rest else round_bf16(first + rest[0])
            assert len(rows.reshape(-1, CHANNELS)) == count
            digest = sha256()
            found = None
            for index, row in enumerate(rows.reshape(-1, CHANNELS)):
                for panel, mode in enumerate(MASK):
                    if not mode:
                        continue
                    words = row[panel * PANEL:(panel + 1) * PANEL]
                    payload, lattice, recovered = transcode(words, grid_bits)
                    digest.update(payload)
                    if found is not None:
                        continue
                    for i, x in enumerate(lattice):
                        j = next((p for p in range(i) if lattice[p] != x and
                                  payload[p + 1] == payload[i + 1]), None)
                        if j is None:
                            continue
                        exchanged = words.copy()
                        exchanged[i], exchanged[j] = exchanged[j], exchanged[i]
                        same, alternative, alternate = native_codes(exchanged, grid_bits)
                        assert same == payload and alternate == recovered
                        assert sum(v * v for v in alternative) == sum(v * v for v in lattice)
                        assert not np.array_equal(exchanged, words)
                        found = dict(resolution=resolution, cut=spec["name"], row=index, panel=panel,
                                     positions=[j, i], lattice=[lattice[j], x],
                                     code=payload[i + 1], header=payload[0])
                        break
            assert found is not None
            witnesses.append(found)
            counts.append(dict(resolution=resolution, cut=spec["name"], rows=count,
                               packed_codes_sha256=digest.hexdigest()))
    return dict(rows=counts, ambiguity=witnesses)


def layout(mask, gap, policy, inline_scan):
    """Produce canonical byte-line lifetimes with a serial local/vector phase."""
    tape = {}
    forbidden = defaultdict(set)
    widths = {}
    tail = 0
    sentinel = 10**6
    for i, mode in enumerate(mask):
        arrives = i * gap
        source = f"source_{i}"
        output = source if policy == "alias" else f"packed_{i}"
        widths[source] = RAW_LINES
        if mode == 0:
            tape[source] = [(line, arrives, sentinel) for line in range(RAW_LINES)]
            continue
        assert mode == 2
        if output != source:
            widths[output] = CODES
        start = max(arrives, tail)
        now = start + (0 if inline_scan else RAW_LINES + 4)
        raw, packed = [], []
        pending, line_out = 1, 0
        for n in range(RAW_LINES):
            now += 1
            raw.append((n, arrives, now))
            now += 1  # 16 conversions at 32 values/tick, rounded up
            pending += LINE // 2
            if pending >= LINE:
                packed.append((line_out, now, sentinel))
                now += 1
                pending -= LINE
                line_out += 1
        assert pending == 1 and line_out == CODES - 1
        packed.append((line_out, now, sentinel))
        now += 1
        if policy == "disjoint_atomic":
            raw = [(line, begin, now) for line, begin, _ in raw]
            packed = [(line, start, end) for line, _, end in packed]
        tape[source] = raw
        if source == output:
            tape[source] += packed
        else:
            tape[output] = packed
            # An out-of-place destination is disjoint from its parent allocation.
            forbidden[source, output].update(a - b for a in range(RAW_LINES) for b in range(CODES))
        tail = now
    groups = sorted(tape)
    for i, a in enumerate(groups):
        for line, low, high in tape[a]:
            assert all(other != line or end <= low or high <= begin
                       for other, begin, end in tape[a] if (other, begin, end) != (line, low, high))
        for b in groups[i + 1:]:
            pairs = {(ao - bo) for ao, al, ah in tape[a] for bo, bl, bh in tape[b] if al < bh and bl < ah}
            pairs |= forbidden[a, b] | {-d for d in forbidden[b, a]}
            forbidden[a, b] = pairs
            forbidden[b, a] = {-d for d in pairs}
    life = sorted((t, d) for spans in tape.values() for _, low, high in spans
                  for t, d in ((low, 1), (high, -1)))
    live = peak = cut = 0
    for tick, delta in life:
        live += delta
        if live > peak:
            peak, cut = live, tick
    tail = max(tail, (len(mask) - 1) * gap)
    # Payload read, decode, and the same RMS/affine/SiLU work as the archive.
    receiver = sum(RAW_LINES if mode == 0 else CODES + 4 for mode in mask) + 96
    return dict(tape=tape, widths=widths, forbidden=forbidden, peak=peak, cut=cut, ticks=tail + receiver,
                ingress_bytes=len(mask) * RAW_LINES * LINE,
                raw_local_bytes=mask.count(2) * RAW_LINES * LINE * (1 if inline_scan else 2),
                packed_writes=mask.count(2) * CODES * LINE)


def address_search(model, lines):
    if lines < model["peak"]:
        return dict(status="infeasible", visited=0, reason="live_bytes")
    domains = {key: tuple(range(lines - width + 1)) for key, width in model["widths"].items()}
    banned = model["forbidden"]
    visited = 0
    slack = lines - model["peak"]
    cut = model["cut"]
    live_at_cut = {key: tuple(delta for delta, start, end in spans if start <= cut < end)
                   for key, spans in model["tape"].items()}
    occupancy = {key: {base: sum(1 << (base + delta) for delta in live_at_cut[key])
                       for base in values} for key, values in domains.items() if live_at_cut[key]}

    def candidates(options, used):
        key = min(options, key=lambda a: (len(options[a]), -len(model["tape"][a]), a))
        choices = [(key, addr) for addr in options[key]]
        if slack:
            return choices
        # At minimum live capacity, every slot at the peak cut must
        # be covered. Branch on a cell if it has fewer possible owners
        # than the most constrained variable has possible bases.
        available = ((1 << lines) - 1) ^ used
        while available:
            bit = available & -available
            owners = [(k, addr) for k, values in options.items() if k in occupancy
                      for addr in values if occupancy[k][addr] & bit]
            if len(owners) < len(choices):
                choices = owners
            if not choices:
                break
            available ^= bit
        return choices

    def solve(options, offsets, used=0):
        nonlocal visited
        if not options:
            return offsets
        if visited == LIMIT:
            return None
        visited += 1
        for key, addr in candidates(options, used):
            updated = {}
            for other, values in options.items():
                if other == key:
                    continue
                ruled = banned[key, other]
                allowed = tuple(x for x in values if x - addr not in ruled)
                if not allowed:
                    break
                updated[other] = allowed
            else:
                found = solve(updated, {**offsets, key: addr}, used | occupancy.get(key, {}).get(addr, 0))
                if found is not None:
                    return found
            if visited == LIMIT:
                return None
        return None

    offsets = None
    if not slack:
        offsets = solve(domains, {})
    else:
        # Some live interval must occupy one of the first slack + 1
        # cells at the maximum-live cut, regardless of fragmentation.
        for key, deltas in sorted(live_at_cut.items()):
            if not deltas:
                continue
            anchored = tuple(x for x in domains[key] if x + min(deltas) <= slack)
            if anchored:
                offsets = solve({**domains, key: anchored}, {})
            if offsets is not None or visited == LIMIT:
                break
    if offsets is None:
        return dict(status="unresolved" if visited == LIMIT else "infeasible", visited=visited)
    live = [(key, offsets[key] + delta, begin, end)
            for key, spans in model["tape"].items() for delta, begin, end in spans]
    for i, (_, address, start, stop) in enumerate(live):
        assert all(other != address or end <= start or stop <= begin for _, other, begin, end in live[:i])
        assert 0 <= address < lines
    return dict(status="feasible", visited=visited, offsets={key: SCRATCH + offset * LINE for key, offset in offsets.items()})


def price(mask, gap, policy, inline_scan):
    model = layout(mask, gap, policy, inline_scan)
    at_budget = address_search(model, (1536 - SCRATCH) // LINE)
    # Check the physically searched range near the abstract peak first.
    low = model["peak"]
    comparisons = []
    for lines in range(low, low + 9):
        result = address_search(model, lines)
        comparisons.append(dict(cap=lines * LINE + SCRATCH, **result))
        if result["status"] == "feasible":
            break
    return dict(mask=mask, gap=gap, policy=policy, inline_scan=inline_scan, at_budget=at_budget, address=comparisons,
                **{k: model[k] for k in ("peak", "ticks", "ingress_bytes", "raw_local_bytes", "packed_writes")})


def buffered_producer(mask, gap):
    """Price a compiler-directed alternative exempt from local raw landings."""
    # The producer's BF16 window persists across scan, encode and narrow
    # transfer. An existing output register file may implement it. Charge
    # it separately to make the different boundary explicit.
    width = RAW_LINES * LINE
    ticks_per_compressed = 4 + 4 + CODES
    assert ticks_per_compressed <= gap
    arrival_end = (len(mask) - 1) * gap
    read_and_activate = sum(RAW_LINES if mode == 0 else CODES + 4 for mode in mask) + 96
    arena = sum(RAW_LINES if mode == 0 else CODES for mode in mask) * LINE
    return dict(mask=mask, gap=gap, local_bytes=arena, producer_hold_bytes=width,
                producer_emit_ticks=ticks_per_compressed, ticks=arrival_end + read_and_activate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    settings = json.loads(PROTOCOL.read_bytes())
    grid_bits = json.loads(FIXTURE_PROTOCOL.read_bytes())["grid_bits"]
    native = verify_rows(json.loads(prior), settings, grid_bits)
    rows = []
    exact_fallback = tuple(0 if i == 6 else mode for i, mode in enumerate(MASK))
    for mask in (MASK, exact_fallback):
        for gap in (16, 24, 32):
            for inline_scan in (False, True):
                for policy in ("disjoint_atomic", "disjoint_range", "alias"):
                    row = price(mask, gap, policy, inline_scan)
                    print(mask, gap, inline_scan, policy, row["ticks"], row["at_budget"]["status"],
                          [(x["cap"], x["status"]) for x in row["address"]], flush=True)
                    rows.append(row)
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                           scratch=SCRATCH, native=native, rows=rows,
                                           buffered_producer=[buffered_producer(mask, gap)
                                                              for mask in (MASK, exact_fallback)
                                                              for gap in (16, 24, 32)]),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
