"""Choose exact or narrow stored prefixes under a finite SiLU receiver contract."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from math import fsum, ldexp, sqrt
from pathlib import Path
import struct

from ltx_silu_retention import (
    LEVELS, PROTOCOL, SLOPE_DENOMINATOR, activation, carrier, load_vectors, slope_bound,
)
from retained_bf16_packet import pack, unpack


MODES = ("bf16", "exact_exp", "e4m3", "int4")
TOLERANCE = 32
PANEL = 128
RAW = 2 * PANEL
# (transaction alignment, clock gap, lanes per tick, common live arena)
PROFILES = ((32, 8, 32, 1536), (32, 32, 32, 1536),
            (32, 32, 32, 2048), (256, 32, 32, 2048))


@dataclass(frozen=True)
class Panel:
    payload: tuple
    budget: int
    charges: tuple
    actual: tuple


def divide(value, rate):
    return (value + rate - 1) // rate


def exact_exponent(values, grid_bits):
    """Reuse the exponent delta representation at the actual N128 width."""
    words = [struct.unpack("<I", struct.pack("<f", ldexp(x, -grid_bits)))[0] >> 16 for x in values]
    exponents = [(word >> 7) & 255 for word in words]
    base = min(exponents)
    width = (max(exponents) - base).bit_length()
    if 3 + PANEL + divide(PANEL * width, 8) >= RAW:
        return RAW
    fractions = bytes((word & 127) | ((word >> 8) & 128) for word in words)
    packet = pack([word - base for word in exponents], width)
    recovered = [((fraction & 128) << 8) | ((base + exp) << 7) | (fraction & 127)
                 for fraction, exp in zip(fractions, unpack(packet, PANEL, width), strict=True)]
    assert words == recovered
    assert [int(ldexp(struct.unpack("<f", struct.pack("<I", word << 16))[0], grid_bits))
            for word in recovered] == values
    return 3 + len(fractions) + len(packet)


def prepared(row, protocol, fixtures):
    eps = protocol["epsilon_denominator"]
    bits = protocol["grid_bits"]
    grid = 1 << bits
    length = len(row)
    den = length * grid * grid
    full_scale = sqrt(length * eps / (den + eps * sum(x*x for x in row)))
    panels = []
    for pos in range(0, length - PANEL, PANEL):
        segment = row[pos:pos+PANEL]
        den += eps * sum(x*x for x in segment)
        int4, e4m3 = (carrier(segment, levels, grid)[2] for levels in LEVELS)
        per_fixture = []
        measured = []
        for pattern in fixtures:
            affine = [pattern[i % len(pattern)] for i in range(pos, pos+PANEL)]
            reference = [activation(x, g, s, full_scale) for x, (g, s) in zip(segment, affine, strict=True)]
            charges = []
            actual = []
            for reconstruction in (e4m3, int4):
                charges.append(sum(
                    ((q-x) * gain * slope_bound("prefix", max(x*gain, q*gain), shift, den, 4*length*eps))**2
                    for x, q, (gain, shift) in zip(segment, reconstruction, affine, strict=True)))
                actual.append(fsum((ref - activation(q, g, s, full_scale))**2
                                   for ref, q, (g, s) in zip(reference, reconstruction, affine, strict=True)))
            per_fixture.append((0, 0, *charges))
            measured.append((0.0, 0.0, *actual))
        panels.append(Panel((RAW, exact_exponent(segment, bits), PANEL+1, PANEL//2+1), den,
                            tuple(per_fixture), tuple(measured)))
    return panels


def port_bytes(panel, mode, alignment):
    return divide(panel.payload[mode], alignment) * alignment


def advance(timeline, panel, mode, profile, observation_passes):
    """Add one input landing, preparation operation and its exact lifetime."""
    alignment, gap, lanes, _ = profile
    tail, writes, reads, events, selected = timeline
    arrival = len(selected) * gap
    size = port_bytes(panel, mode, alignment)
    aliased = mode == 0 or mode == 1 and panel.payload[mode] == RAW
    start = max(arrival, tail)
    # This serial preparation envelope prices an actual reconstruction
    # reduction, including a failed observer when the policy compares modes.
    observation = divide(observation_passes * PANEL, lanes)
    encoding = 0 if aliased else divide(2 * PANEL, lanes)
    decoding = 0 if aliased else divide(PANEL, lanes)
    finish = start + observation + encoding + divide(size, alignment)
    delta = [(arrival, RAW)]
    if not aliased:
        delta.extend(((start + observation, size), (finish, -RAW)))
    return finish, writes + size, reads + divide(size, alignment) + decoding, (*events, *delta), (*selected, mode)


def physical_peak(timeline, profile):
    events = (*timeline[3], (7 * profile[1], RAW))
    # A store's last read releases the exact landing reservation at its
    # completion. Same-tick releases can precede the next admission.
    ordered = sorted(events)
    live = peak = 0
    for _, delta in ordered:
        live += delta
        peak = max(peak, live)
    return peak


def finish(timeline, profile):
    alignment, gap, lanes, cap = profile
    tail, written, reads, _, mask = timeline
    peak = physical_peak(timeline, profile)
    if peak > cap:
        return None
    # Common read of the final panel and the same RMS and SiLU work.
    final = max(tail, len(mask) * gap) + reads + divide(RAW, alignment) + divide(8 * PANEL * 3, lanes)
    return dict(ticks=final, peak=peak, stored=written + RAW, mask=mask)


def select(panels, profile, eps, policy, fixture=None, exhaustive=False):
    mode_menu = (0,) if policy == "raw" else (0, 1) if policy == "exact" else range(4)
    observation_passes = 0 if policy in ("raw", "exact") else 8 if policy == "shared_costly" else 4
    reserve = policy in ("exact", "shared_reserve", "shared_costly")
    receivers = len(panels[0].charges)
    used_receivers = (fixture,) if policy == "known" else range(receivers)
    initial = (0, 0, 0, (), ())
    best = None

    def options(timeline, loss, position):
        panel = panels[position]
        candidates = []
        for mode in mode_menu:
            if mode == 1 and panel.payload[mode] == RAW:
                continue
            after = tuple(a + charge[mode] for a, charge in zip(loss, panel.charges, strict=True))
            if any(after[i] * eps * TOLERANCE**2 > panel.budget * SLOPE_DENOMINATOR**2 for i in used_receivers):
                continue
            next_row = advance(timeline, panel, mode, profile, observation_passes)
            candidate = finish(next_row, profile)
            if candidate is not None:
                candidates.append((candidate, next_row, after))
        raw_suffix = timeline[1] + (len(panels) - position + 1) * RAW
        if reserve and raw_suffix > profile[-1]:
            return sorted(candidates, key=lambda x: (x[0]["stored"], x[0]["ticks"], x[0]["peak"]))
        return sorted(candidates, key=lambda x: (x[0]["ticks"], x[0]["peak"], x[0]["stored"]))

    def search(timeline, loss, position):
        nonlocal best
        if position == len(panels):
            value = finish(timeline, profile)
            if best is None or value["ticks"] < best["ticks"]:
                best = value
            return
        available = options(timeline, loss, position)
        for estimated, trial, charge in available if exhaustive else available[:1]:
            if best is not None and estimated["ticks"] >= best["ticks"]:
                continue
            search(trial, charge, position + 1)

    search(initial, (0,) * receivers, 0)
    if best is None:
        return None
    rms = tuple(sqrt(fsum(panel.actual[i][mode] for panel, mode in zip(panels, best["mask"], strict=True))
                     / (8 * PANEL)) for i in range(receivers))
    assert all(rms[i] <= 1 / TOLERANCE + 1e-12 for i in used_receivers)
    return dict(**best, rms=rms, safe_all=max(rms) <= 1 / TOLERANCE + 1e-12)


def minimum_fast_ingress():
    """Lower bounds at the eighth landing, ignoring value-dependent limits."""
    alignment, gap, lanes, cap = PROFILES[0]
    time = 7 * gap
    smallest = {"exact": 3 + PANEL, "shared": PANEL//2 + 1}
    work = {"exact": 0, "shared": 4 * PANEL}
    limits = {}
    for mode in smallest:
        wire = divide(smallest[mode], alignment) * alignment
        duration = divide(work[mode] + 2 * PANEL, lanes) + wire // alignment
        max_retired = time // duration
        lower = 8 * RAW - max_retired * (RAW - wire)
        limits[mode] = dict(minimum_ticks=duration, minimum_packet_bytes=wire,
                            maximum_converted=max_retired, lower_live_at_last=lower, excludes=lower > cap)
    return limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    settings = json.loads(protocol_bytes)
    fixtures = list(settings["fixtures"].values())
    eps = settings["epsilon_denominator"]
    seen = set()
    rows = []
    for keys, values in load_vectors(settings):
        panels = prepared(values, settings, fixtures)
        source = tuple(keys[:2])
        exact_search = source not in seen
        seen.add(source)
        outcomes = []
        for profile in PROFILES:
            modes = {name: select(panels, profile, eps, name) for name in ("raw", "exact", "shared", "shared_reserve", "shared_costly")}
            modes["known_identity"] = select(panels, profile, eps, "known", fixture=0)
            if exact_search:
                modes["shared_oracle"] = select(panels, profile, eps, "shared", exhaustive=True)
                modes["exact_oracle"] = select(panels, profile, eps, "exact", exhaustive=True)
                for name in ("shared", "exact"):
                    if modes[name] is not None:
                        assert modes[name + "_oracle"]["ticks"] <= modes[name]["ticks"]
            if profile[0] == RAW and modes["shared"] is not None:
                assert modes["raw"]["ticks"] <= modes["shared"]["ticks"]
            modes["exact_settled_floor"] = RAW + sum(
                min(port_bytes(panel, mode, profile[0]) for mode in (0, 1)) for panel in panels)
            if modes["exact"] is not None:
                assert modes["exact"]["peak"] >= modes["exact_settled_floor"]
            outcomes.append(modes)
        rows.append(dict(labels=keys, profiles=outcomes))
    assert len(rows) == 320 and len(seen) == 4
    for i, profile in enumerate(PROFILES):
        print(profile, {key: sum(row["profiles"][i].get(key) is not None for row in rows)
                        for key in ("raw", "exact", "shared", "shared_reserve", "shared_costly",
                                    "known_identity", "shared_oracle", "exact_oracle")})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", protocol_sha256=sha256(protocol_bytes).hexdigest(),
                                          profiles=PROFILES, fast_ingress_bounds=minimum_fast_ingress(), rows=rows), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
