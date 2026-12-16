"""Independently verify promotion, cancellation and header optima."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_bf16_common_lattice import domain, source_value, upper_endpoint_oracle
from bf16_common_lattice import grouped


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-lattice-promotion-20261216/protocol.json"
AXIS = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((2, 1), (1, -1)), ((1, 1), (3, -1)))


def integer(word):
    numerator, denominator = source_value(word).as_integer_ratio()
    return numerator << (134 - denominator.bit_length())


@lru_cache
def exact_domain(value, bits):
    if not value:
        return -148, 127
    magnitude = abs(value)
    cap = (1 << (bits - 1)) - (value > 0)
    left, right = -148, 127
    while left < right:
        middle = (left + right) // 2
        shift = middle + 133
        fits = (magnitude <= cap << shift) if shift >= 0 else (magnitude << -shift <= cap)
        if fits:
            right = middle
        else:
            left = middle + 1
    upper = -133
    while magnitude % 2 == 0:
        upper += 1
        magnitude //= 2
    upper = min(127, upper)
    return (left, upper) if left <= upper else None


def intersect(intervals):
    if any(interval is None for interval in intervals):
        return None
    start, end = max(row[0] for row in intervals), min(row[1] for row in intervals)
    return (start, end) if start <= end else None


def passes(interval, h):
    return interval is not None and h in range(interval[0], interval[1] + 1)


def capture(pairs, width, header):
    channels = []
    for start in range(0, len(pairs), 8):
        tile = [None] * 16
        joint = [None] * 16
        for offset, (a, b) in enumerate(pairs[start:start + 8]):
            state_a, state_b = domain(a, width)[0], domain(b, width)[0]
            accepted = passes(state_a, header) and passes(state_b, header)
            tile[offset] = (integer(a), state_a)
            tile[offset + 8] = (integer(b), state_b)
            joint[offset] = joint[offset + 8] = accepted
        channels.append((tile, joint))
    return channels


def divide(value, header):
    shift = header + 133
    return shift <= 0 or value & ((1 << shift) - 1) == 0


def audit_row(row, pairs, packet_sizes):
    header = row["source_header"]
    width = row["width"]
    source = capture(pairs, width, header)
    output_paths = defaultdict(list)
    for tile, native in source:
        for dy, dx, ky, kx in product(range(2), range(2), range(3), range(3)):
            pos = (dy + ky)*4 + dx + kx
            interval = tile[pos][1]
            slot = dy * 18 + dx * 9 + ky * 3 + kx
            lane = passes(interval, header)
            output_paths["direct", slot].append((native[pos], lane, lane, False, interval))
        vertical = {}
        for a, x in product(range(4), repeat=2):
            signed = [(tile[y * 4 + x][0], sign) for y, sign in AXIS[a]]
            values = [el[0] for el in signed]
            vertical[a, x] = (
                sum(value * sign for value, sign in signed),
                all(native[y * 4 + x] for y, _ in AXIS[a]),
                all(passes(tile[y * 4 + x][1], header) for y, _ in AXIS[a]),
                all(divide(value, header) for value in values),
            )
        for a, b in product(range(4), repeat=2):
            chosen = [(vertical[a, x], sign) for x, sign in AXIS[b]]
            exact = sum(state[0] * sign for state, sign in chosen)
            supported = all(state[1] for state, _ in chosen)
            lane = all(state[2] for state, _ in chosen)
            cancellation = divide(exact, header) and not all(state[3] for state, _ in chosen)
            interval = exact_domain(exact, width + 2)
            output_paths["winograd", 4*a+b].append((supported, lane, passes(interval, header),
                                                      cancellation, interval))

    all_domains = {}
    for path in ("direct", "winograd"):
        vectors = [fragment for (mode, _), fragment in output_paths.items() if mode == path]
        out = dict(fragments=len(vectors), lanes=sum(map(len, vectors)))
        for p, name in enumerate(("pair", "individual", "exact", "residue_cancellation")):
            out[name + "_lanes"] = sum(lane[p] for vector in vectors for lane in vector)
            if p < 3:
                out[name + "_fragments"] = sum(all(lane[p] for lane in vector) for vector in vectors)
        for size in packet_sizes:
            at_header = independent = count = 0
            for vector in vectors:
                for start in range(0, len(vector), size):
                    count += 1
                    interval = intersect([lane[-1] for lane in vector[start:start + size]])
                    independent += interval is not None
                    at_header += passes(interval, header)
            out.update({
                f"packets_{size}": count, f"packets_{size}_source_header": at_header,
                f"packets_{size}_independent_header": independent,
            })
        assert out == row[path]
        all_domains[path] = [intersect([lane[-1] for lane in vector]) for vector in vectors]
    for q, path in enumerate(("direct", "winograd")):
        fit, best = upper_endpoint_oracle(all_domains[path])
        measured = {name: sum(passes(interval, best) for interval in candidates)
                    for name, candidates in all_domains.items()}
        assert fit == measured[path]
        assert row["fragment_oracles"][q] == dict(exponent=best, **measured)


def tally(rows):
    results = defaultdict(Counter)
    for row in rows:
        label = "LTX" if row["key"][0].startswith("LTX") else "SANA"
        for population in (["all", "hybrid"] if row["selected_mode"] else ["all"]):
            counters = results[f"{label}/{row['width']}/{population}"]
            for field in ("source_pairs", "source_fits"):
                counters[field] += row[field]
            counters["groups"] += 1
            for index, path in enumerate(("direct", "winograd")):
                for key, value in row[path].items():
                    counters[f"{path}_{key}"] += value
                counters[f"{path}_oracle_fragments"] += row["fragment_oracles"][index][path]
    return {key: dict(values) for key, values in results.items()}


def reject(row, pairs, packet_sizes):
    try:
        audit_row(row, pairs, packet_sizes)
    except AssertionError:
        return
    raise AssertionError("Corruption accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    source_bytes = (ROOT / protocol["source"]).read_bytes()
    capsule = (ROOT / protocol["parent"]).read_bytes()
    assert sha256(source_bytes).hexdigest() == protocol["source_sha256"]
    assert sha256(capsule).hexdigest() == protocol["parent_sha256"]
    with zipfile.ZipFile(BytesIO(capsule)) as archive:
        prior = json.loads(gzip.decompress(archive.read("records.json.gz")))
    wanted = { (tuple(row["key"]), row["width"]): row for row in prior["records"]
               if row["key"][-1] == protocol["channel_group"] }
    source = json.loads(source_bytes)
    source["channel_groups"] = [protocol["channel_group"]]
    report = json.loads(gzip.decompress((args.directory / "promotion.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol_bytes).hexdigest()
    data = {}
    for spec in source["archives"]:
        for key, words in grouped(spec, source):
            data[key] = [(first >> 16, second >> 16) for first, second in words]
    assert len(report["rows"]) == len(wanted)
    assert {(tuple(row["key"]), row["width"]) for row in report["rows"]} == wanted.keys()
    sizes = protocol["packet_channels"]
    for row in report["rows"]:
        key, width = tuple(row["key"]), row["width"]
        old = wanted[key, width]
        assert (row["selected_mode"], row["source_header"], row["source_pairs"], row["source_fits"]) == (
            old["mode"], old["header"], old["pairs"], old["fits"])
        audit_row(row, data[key], sizes)
    assert tally(report["rows"]) == report["counts"]
    first = report["rows"][0]
    pairs = data[tuple(first["key"])]
    reject(first | {"direct": first["direct"] | {"exact_fragments": 99}}, pairs, sizes)
    reject(first | {"winograd": first["winograd"] | {"residue_cancellation_lanes": -1}}, pairs, sizes)
    reject(first | {"fragment_oracles": [{}, first["fragment_oracles"][1]]}, pairs, sizes)
    audit = dict(groups=len(data), cases=len(report["rows"]),
                 counts=report["counts"], rejected_corruptions=3)
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Verified promotion and cancellation for {audit['cases']} width/group cases",
          flush=True)


if __name__ == "__main__":
    main()
