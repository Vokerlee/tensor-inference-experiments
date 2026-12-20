"""Measure exact BF16 record sizes on the cold LTX four-patch ingress trace."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from ltx_capture_data import attachment
from ltx_direct_ring_capture import CONTROL, PRIOR, TAP_DEPTH, direct_capture
from ltx_nonstallable_ingress import fifo_peak
from ltx_spatial_pair_service import CHANNELS, LHS, N, RHS, STRIPES, WIDTH, div_up, k_groups
from retained_bf16_packet import RAW, decode, encode_exponent


REPORTS = CONTROL.parent.parent
CAPTURE = REPORTS / "2026-12-02-ltx-native-convolution-captures" / "ltx-bitchecked-native256-20261202"
LIMIT = 5 * 2 * 1024**2 // 8
ORIGINAL = 1_543_040
ROWS = 4
WORD = 32
META = 4
HEAD = 32
PROFILES = ((0, 0), (1, 1), (3, 3))


def supported_records(index, call):
    data = attachment(CAPTURE, call["arrays"], call["arrays_sha256"])
    patches = data["patches"]
    assert patches.shape == (4, CHANNELS, 4, 6, 6) and patches.dtype == np.dtype("<f4")
    words = patches.view(np.uint32)
    assert np.all((words & 65535) == 0)
    bf16 = (words >> 16).astype("<u2")
    coords = [tuple(map(int, row)) for row in data["positions"]]
    assert set(coords) == {(0, 0, y, x) for y in (0, 4) for x in (0, 4)}
    order = sorted(range(len(coords)), key=coords.__getitem__)
    records = []
    geometry = []
    sizes = Counter()
    digest = sha256()
    for temporal in range(2):
        for j in order:
            _, _, y, x = coords[j]
            raster = np.moveaxis(bf16[j, :, temporal:temporal + 3], 0, -1).reshape(STRIPES, WIDTH // 2)
            inside = np.ones((3, 6, 6, CHANNELS // (WIDTH // 2)), dtype=bool)
            for row, col in np.ndindex(6, 6):
                inside[:, row, col] = 0 <= y + row - 1 < 8 and 0 <= x + col - 1 < 8
            for value, interior in zip(raster, inside.ravel(), strict=True):
                packet = tuple(map(int, value))
                fixed_zero = not interior
                if fixed_zero:
                    assert not any(packet)
                if not any(packet):
                    exact_payload = 0
                    restored = (0,) * len(packet)
                    kind = "zero"
                else:
                    coded = encode_exponent(packet)
                    restored = decode(coded, lanes=len(packet))
                    exact_payload = WIDTH if coded[0] == RAW else len(coded)
                    kind = "raw" if coded[0] == RAW else "exponent"
                assert restored == packet
                digest.update(value.tobytes())
                records.append(exact_payload)
                geometry.append(0 if fixed_zero else WIDTH)
                sizes[kind, exact_payload] += 1
    assert len(records) == 8 * STRIPES
    return dict(call=index, digest=digest.hexdigest(), exact=records, geometry=geometry,
                sizes=[[k, b, count] for (k, b), count in sorted(sizes.items())])


def peak_event(events):
    active = high = 0
    when = 0
    for tick in sorted(events):
        active += events[tick]
        assert active >= 0
        if active > high:
            high, when = active, tick
    assert active == 0
    return high, when


def payload_peak(sizes, writes):
    events = Counter()
    for i, (n, tick) in enumerate(zip(sizes, writes, strict=True)):
        if tick > i:
            events[i] += n
            events[tick] -= n
    return peak_event(events)


def transfer(sizes, writes, latency, *, aligned):
    """Charge exact data and a descriptor lane on a fixed append/pop schedule."""
    encode, decode_ticks = latency
    queue = Counter()
    temporary = Counter()
    metadata = Counter()
    writes_at = Counter()
    reads_at = Counter()
    total_encoded = 0
    short = 0
    for arrival, (size, retire) in enumerate(zip(sizes, writes, strict=True)):
        if retire == arrival:
            continue
        # A few newly arrived stripes can be forwarded straight from a
        # bounded raw staging latch before a packed round trip is possible.
        issued = arrival + encode
        unpack = retire - decode_ticks - 1
        if unpack <= issued:
            temporary[arrival] += WIDTH
            temporary[retire] -= WIDTH
            short += 1
            continue
        stored = div_up(size, WORD) * WORD if aligned else size
        writes_at[issued] += stored
        reads_at[unpack] += stored
        metadata[arrival] += META
        metadata[retire] -= META
        temporary[arrival] += WIDTH
        temporary[issued + 1] -= WIDTH
        queue[issued] += stored
        queue[unpack + 1] -= stored
        temporary[unpack + 1] += WIDTH
        temporary[retire] -= WIDTH
        total_encoded += stored
    combined = queue.copy()
    combined.update(temporary)
    combined.update(metadata)
    peak, when = peak_event(combined)
    # Independent rates reproduce the archived independent append/pop
    # FIFO assumption. An extra single-port test sums simultaneous service.
    peak_store = max(writes_at.values(), default=0)
    peak_load = max(reads_at.values(), default=0)
    one_port = max((writes_at[t] + reads_at[t] for t in writes_at.keys() | reads_at.keys()), default=0)
    return dict(peak=peak + HEAD, peak_tick=when, queue_peak=peak_event(queue)[0],
                temporary_peak=peak_event(temporary)[0], metadata_peak=peak_event(metadata)[0],
                maximum_append=peak_store, maximum_pop=peak_load, maximum_shared=one_port,
                max_descriptor_bytes_per_port=META, raw_short_path=short, total_encoded=total_encoded)


def replay(records, writes, raw_peak, budget):
    exact = records["exact"]
    static = records["geometry"]
    info = {name: payload_peak(sizes, writes)[0] for name, sizes in
            (("raw", [WIDTH] * len(writes)), ("static_padding", static), ("exact", exact))}
    assert info["raw"] == raw_peak
    rows = []
    for name, entries in (("static_padding", static), ("exact", exact)):
        for mode, align in (("byte_ideal", False), ("aligned", True)):
            for latency in PROFILES:
                result = transfer(entries, writes, latency, aligned=align)
                rows.append(dict(mode=mode, encoding=name, latency=latency,
                                 fits=result["peak"] <= budget,
                                 port_ok=max(result["maximum_append"], result["maximum_pop"]) <= WIDTH,
                                 **result))
    return dict(ideal_peaks=info, profiles=rows)


def run():
    archive = json.loads(gzip.decompress(CONTROL.read_bytes()))
    source = json.loads(gzip.decompress(PRIOR.read_bytes()))
    evidence = next(r for r in source["evidence"] if r["resolution"] == 256)
    spatial = next(r for r in evidence["configurations"] if r["case"] == "spatial-sfc46")
    first = spatial["calls"][1]
    planes, rest = divmod(first["cold_rhs_bytes"], (CHANNELS // N) * len(k_groups()) * RHS)
    assert rest == 0 and first["modes"][0]["patches"] == 8
    writes = []
    _, holding, ring, _, details = direct_capture(ROWS, k_groups(), archive["transform_ticks"], planes,
                                                  depth=TAP_DEPTH, arrival_period=1, writes=writes)
    raw = fifo_peak(writes, 1) * WIDTH
    base = holding + ring + ROWS * len(k_groups()) * planes * LHS + WIDTH + 2 * RHS
    assert base + raw == ORIGINAL and raw == 809984
    budget = LIMIT - base
    report_path = CAPTURE / "report.json.gz"
    report = json.loads(gzip.decompress(report_path.read_bytes()))
    results = []
    for i in (1, 2):
        call = report["calls"][i]
        assert call["layer"] == spatial["calls"][i]["layer"]
        records = supported_records(i, call)
        cases = []
        # The two original temporal batches and a second grouping of
        # the same captured patches test FIFO dependence on traversal.
        groups = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 4, 1, 5), (2, 6, 3, 7))
        for order in groups:
            selection = [j for i in order for j in range(i * STRIPES, (i + 1) * STRIPES)]
            chosen = {k: [records[k][i] for i in selection] for k in ("geometry", "exact")}
            cases.append(dict(order=order, **replay(chosen, writes, raw, budget)))
        results.append(dict(layer=call["layer"], attachment=call["arrays_sha256"],
                            words_sha256=records["digest"], sizes=records["sizes"], cases=cases))
        print(call["layer"], [r["ideal_peaks"] for r in cases], flush=True)
    return dict(raw_peak=raw, budget=budget, base=base, limit=LIMIT, tested_rows=ROWS,
                ring_sha256=details["bank_schedule_sha256"], capture_sha256=sha256(report_path.read_bytes()).hexdigest(),
                hashes={p.parent.name: sha256(p.read_bytes()).hexdigest() for p in (CONTROL, PRIOR)},
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.parse_args().output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")
