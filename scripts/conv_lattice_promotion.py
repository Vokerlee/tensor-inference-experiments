"""Track BF16 escapes from captured source pairs into convolution fragments."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import (
    best,
    field_parts,
    grouped,
    includes,
    intersection,
    minimum_header,
    word_interval,
)
from lowbit_convolution_vector_contract import BT


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-lattice-promotion-20261216/protocol.json"
UNIT = -133


def raw_integer(word):
    magnitude, exponent = field_parts(word)
    value = magnitude << (exponent - UNIT)
    return -value if word & 0x8000 else value


def exact_domain(value, bits):
    if not value:
        return -148, 127
    magnitude = abs(value)
    limit = (1 << (bits - 1)) - int(value > 0)
    lower = max(-148, minimum_header(magnitude, UNIT, limit))
    upper = min(127, UNIT + (magnitude & -magnitude).bit_length() - 1)
    return (lower, upper) if lower <= upper else None


def source_arrays(raw_pairs):
    result = []
    for position in range(0, len(raw_pairs), 8):
        pairs = raw_pairs[position:position + 8]
        result.append(tuple([left for left, _ in pairs] + [right for _, right in pairs]))
    return result


def supports():
    direct = [tuple((4 * (y + i) + x + j, 1) for i, j in product(range(3), repeat=2))
              for y, x in product(range(2), repeat=2)]
    direct = [(term,) for output in direct for term in output]
    transformed = [tuple((4*y + x, BT[i][y] * BT[j][x])
                         for y, x in product(range(4), repeat=2) if BT[i][y] and BT[j][x])
                   for i, j in product(range(4), repeat=2)]
    return direct, transformed


def reduce_intervals(intervals):
    common = (-148, 127)
    for interval in intervals:
        common = intersection(common, interval)
        if common is None:
            break
    return common


def fragment_domain(inputs, supports_for_path, width, header, path, packet_sizes):
    transformed = path == "winograd"
    prepared = []
    for words in inputs:
        values = [raw_integer(word) for word in words]
        source_intervals = [word_interval(word, width)[0] for word in words]
        coupled = [intersection(source_intervals[i], source_intervals[i+8]) for i in range(8)]
        prepared.append((values, source_intervals, coupled))
    fragments = []
    for support in supports_for_path:
        indices = [index for index, _ in support]
        terms = []
        for values, source_intervals, coupled in prepared:
            via_pair = all(includes(coupled[index % 8], header) for index in indices)
            via_lane = all(includes(source_intervals[index], header) for index in indices)
            if transformed:
                z = sum(values[index] * weight for index, weight in support)
                output_interval = exact_domain(z, width + 2)
                unit_shift = header - UNIT
                input_grid = unit_shift <= 0 or all(values[index] % (1 << unit_shift) == 0
                                                    for index in indices)
                grid = unit_shift <= 0 or z % (1 << unit_shift) == 0
            else:
                index = indices[0]
                output_interval = source_intervals[index]
                input_grid = grid = False
            exact = includes(output_interval, header)
            assert not via_pair or via_lane
            assert not via_lane or exact
            terms.append((via_pair, via_lane, exact, not input_grid and grid, output_interval))
        fragments.append(terms)
    metrics = {}
    for index, name in enumerate(("pair", "individual", "exact", "residue_cancellation")):
        metrics[name + "_lanes"] = sum(term[index] for fragment in fragments for term in fragment)
        if index < 3:
            metrics[name + "_fragments"] = sum(all(term[index] for term in fragment)
                                               for fragment in fragments)
    domains = [reduce_intervals(term[-1] for term in fragment) for fragment in fragments]
    metrics["fragments"] = len(fragments)
    metrics["lanes"] = len(inputs) * len(fragments)
    for size in packet_sizes:
        packets = [fragment[start:start + size] for fragment in fragments
                   for start in range(0, len(fragment), size)]
        metrics[f"packets_{size}"] = len(packets)
        metrics[f"packets_{size}_source_header"] = sum(all(term[2] for term in packet)
                                                       for packet in packets)
        metrics[f"packets_{size}_independent_header"] = sum(
            reduce_intervals(term[-1] for term in packet) is not None for packet in packets
        )
    return metrics, domains


def compare(key, words, record, direct, winograd, packet_sizes):
    width, header = record["width"], record["header"]
    groups = source_arrays(words)
    assert len(groups) == key[-1]
    direct_metrics, direct_intervals = fragment_domain(groups, direct, width, header,
                                                        "direct", packet_sizes)
    winograd_metrics, winograd_intervals = fragment_domain(groups, winograd, width, header,
                                                            "winograd", packet_sizes)
    chosen = []
    for path in (direct_intervals, winograd_intervals):
        fit, exponent = best(path)
        # Report how many fragments on both paths are clean at this new
        # header, while still holding the same raw source state.
        other_counts = tuple(sum(includes(interval, exponent) for interval in candidates)
                             for candidates in (direct_intervals, winograd_intervals))
        assert fit == other_counts[len(chosen)]
        chosen.append(dict(exponent=exponent, direct=other_counts[0], winograd=other_counts[1]))
    return dict(key=key, width=width, selected_mode=record["mode"], source_header=header,
                source_pairs=record["pairs"], source_fits=record["fits"],
                direct=direct_metrics, winograd=winograd_metrics, fragment_oracles=chosen)


def summarize(rows):
    totals = {}
    for row in rows:
        family = "LTX" if row["key"][0].startswith("LTX") else "SANA"
        for population in (("all", "hybrid") if row["selected_mode"] else ("all",)):
            token = f'{family}/{row["width"]}/{population}'
            stats = totals.setdefault(token, Counter())
            stats.update(groups=1, source_pairs=row["source_pairs"], source_fits=row["source_fits"])
            for index, name in enumerate(("direct", "winograd")):
                stats.update({f"{name}_{key}": value for key, value in row[name].items()})
                stats[f"{name}_oracle_fragments"] += row["fragment_oracles"][index][name]
    return {key: dict(value) for key, value in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    source_raw = (ROOT / protocol["source"]).read_bytes()
    parent_raw = (ROOT / protocol["parent"]).read_bytes()
    assert sha256(source_raw).hexdigest() == protocol["source_sha256"]
    assert sha256(parent_raw).hexdigest() == protocol["parent_sha256"]
    source_protocol = json.loads(source_raw)
    with zipfile.ZipFile(BytesIO(parent_raw)) as archive:
        parent = json.loads(gzip.decompress(archive.read("records.json.gz")))
    assert parent["fp32_groups"] == []
    group = protocol["channel_group"]
    parent_records = {(tuple(row["key"]), row["width"]): row for row in parent["records"]
                      if row["key"][-1] == group}
    assert len(parent_records) == sum(row["key"][-1] == group for row in parent["records"])
    source_protocol["channel_groups"] = [group]
    direct, winograd = supports()
    rows = []
    for spec in source_protocol["archives"]:
        for key, source in grouped(spec, source_protocol):
            assert all(value & 65535 == 0 for pair in source for value in pair)
            words = [(a >> 16, b >> 16) for a, b in source]
            for width in source_protocol["bits"]:
                rows.append(compare(key, words, parent_records[key, width], direct, winograd,
                                    protocol["packet_channels"]))
    counts = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(raw).hexdigest(), rows=rows, counts=counts)
    (args.output / "promotion.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Tracked {len(rows)} exact spatial fragment groups at their archived headers", flush=True)


if __name__ == "__main__":
    main()
