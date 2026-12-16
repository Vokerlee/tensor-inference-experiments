"""Check spatial residual replay independently of the incremental pullback."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import G, block_inputs, filter_value, integer, round_independently
from audit_conv_joint_relu import load_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-shared-spatial-residual-20261216/protocol.json"
WINDOWS = tuple(tuple((r, c, 4 * (y + r) + x + c)
                      for r, c in product(range(3), repeat=2))
                for y, x in product(range(2), repeat=2))
SCALED_AXIS = ((1, 1, 1, 0), (0, 1, -1, -1))


def unpack_axis(row):
    """Solve B^T x = row, and return 2*x without fractions."""
    first, second, third, fourth = row
    x1, x2 = second - third, second + third
    return (2 * first + x2, x1, x2, x1 - 2 * fourth)


def spatial_planes(active):
    stage = [list(zip(*(unpack_axis(column) for column in zip(*active[r:r + 4], strict=True)),
                      strict=True)) for r in range(0, 16, 4)]
    images = []
    for c in range(4):
        columns = zip(*(row[c] for row in stage), strict=True)
        images.append(list(zip(*(unpack_axis(column) for column in columns), strict=True)))
    return [images[c][r] for r, c in product(range(4), repeat=2)]


def algebra():
    checks = 0
    for plane in range(16):
        active = [[int(index == plane)] for index in range(16)]
        reconstructed = spatial_planes(active)
        y, x = divmod(plane, 4)
        for site, window in enumerate(WINDOWS):
            v, u = divmod(site, 2)
            for r, c, pixel in window:
                expected = SCALED_AXIS[v][y] * SCALED_AXIS[u][x] * G[y][r] * G[x][c]
                assert reconstructed[pixel][0] == expected
                checks += 1
    return checks


def original_extrema(case, lanes, outputs, size):
    return [
        [
            [
                (min(group), max(group))
                for group in ([filter_value(lane, o, r, c, case["family"])
                               for lane in range(start, start + size)]
                              for start in range(0, lanes, size))
            ]
            for r, c in product(range(3), repeat=2)
        ] for o in range(outputs)
    ]


def projection_masses(reference, residual, size, denominator):
    """Use positive/negative masses rather than the midpoint/radius representation."""
    vectors = []
    for index in range(denominator + 1):
        vectors.append([index * x + denominator * e
                        for x, e in zip(reference, residual, strict=True)])
        vectors.append([index * x + (index - denominator) * e
                        for x, e in zip(reference, residual, strict=True)])
    result = []
    for vector in vectors:
        sums = []
        for start in range(0, len(reference), size):
            span = vector[start:start + size]
            positive = sum(word for word in span if word > 0)
            sums.append((positive, sum(span) - positive))
        result.append(sums)
    return result


def spatial_inputs(raw, lanes):
    reference = []
    for pixel in range(16):
        side, entry = divmod(pixel, 8)
        reference.append([integer(raw[8 * lane + entry][side]) << 17 for lane in range(lanes)])
    return reference


def verify_winograd(case, raw, outputs, denom, size):
    lanes = len(raw) // 8
    kernels = original_extrema(case, lanes, outputs, size)
    inputs = spatial_inputs(raw, lanes)
    residuals = [round_independently(row, case["bits"]) for row, _, _
                 in block_inputs(raw, outputs, case["family"], case["path"])]
    assert [header for header, _ in residuals] == [block["header"] for block in case["records"]]
    active = [[0] * lanes for _ in range(16)]
    records = []
    for prefix in range(len(case["order"]) + 1):
        if prefix:
            packet = case["order"][prefix - 1]
            active[packet] = residuals[packet][1]
        pulled = spatial_planes(active)
        moments = [projection_masses(x, e, size, denom)
                   for x, e in zip(inputs, pulled, strict=True)]
        worst_relu, worst_threshold = 0, 0
        for output, extrema in enumerate(kernels):
            pivot = case["reference"][4 * output + 1]
            for window in WINDOWS:
                support = [sum(
                    2 * (high * plus + low * minus)
                    for tap, (_, _, pixel) in enumerate(window)
                    for (low, high), (plus, minus)
                    in zip(extrema[tap], moments[pixel][projection], strict=True)
                ) for projection in range(2 * (denom + 1))]
                worst_relu = max(worst_relu, min(support[0::2]), min(support[1::2]))
                stress = [value - (index // 2) * pivot for index, value in enumerate(support)]
                worst_threshold = max(worst_threshold, min(stress[0::2]), min(stress[1::2]))
        records.extend([["relu", prefix, worst_relu], ["threshold", prefix, worst_threshold]])
    return records


def verify_direct(case, raw, outputs, size, view):
    # A packed direct tap uses exactly 4 times the original spatial weights.
    intervals = original_extrema(case, len(raw) // 8, outputs, size)
    counts, residuals = [0], []
    for packet, (row, kernel, _) in enumerate(block_inputs(raw, outputs, case["family"], "im2col")):
        tap = packet % 9
        for weights, weight_intervals in zip(kernel, intervals, strict=True):
            for start in range(0, len(row), size):
                slab = weights[start:start + size]
                low, high = weight_intervals[tap][start // size]
                assert (min(slab), max(slab)) == (4 * low, 4 * high)
        header, delta = round_independently(row, case["bits"])
        assert header == case["records"][packet]["header"]
        residuals.append(tuple(delta))
    pixel_of = [position for window in WINDOWS for _, _, position in window]
    selected = set()
    for block in case["order"]:
        selected.add(block)
        representations = [set() for _ in range(16)]
        zero = (0,) * len(residuals[0])
        for packet, pixel in enumerate(pixel_of):
            representations[pixel].add(residuals[packet] if packet in selected else zero)
        counts.append(sum(len(versions) > 1 for versions in representations))
    return [[row["receiver"], row["prefix"], row["bounds"][2]] for row in view["stats"]], counts


def provenance(spec):
    files = ("box_protocol", "box_evidence")
    for field in files:
        assert sha256((ROOT / spec[field]).read_bytes()).hexdigest() == spec[f"{field}_sha256"]
    box = json.loads((ROOT / spec["box_protocol"]).read_text())
    for field in ("joint_protocol", "joint_evidence"):
        assert sha256((ROOT / box[field]).read_bytes()).hexdigest() == box[f"{field}_sha256"]
    parent_spec = json.loads((ROOT / box["joint_protocol"]).read_text())
    source, cases, raw = load_inputs(parent_spec)
    with zipfile.ZipFile(ROOT / box["joint_evidence"]) as archive:
        prepared = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    with zipfile.ZipFile(ROOT / spec["box_evidence"]) as archive:
        continuous = json.loads(gzip.decompress(archive.read("certificates.json.gz")))["certificates"]
    return source, cases, raw, prepared, continuous


def compare_choices(row, view, bounds, roots, case, denominator):
    assert row["bounds"] == bounds
    actual = {(item["receiver"], item["prefix"]): item["bounds"][-1] for item in view["stats"]}
    assert all(value >= actual[name, prefix] for name, prefix, value in bounds)
    expected = {}
    for scope, prior in view["selected"].items():
        receiver, budget = scope.split("/")
        budget = int(budget)
        amplitude = case["amplitude"]
        prepared = max([prior["joint"]] + [
            cert["prefix"] for cert in roots if cert["receiver"] == receiver and "bound" in cert
            and cert["bound"][0] * budget <= cert["bound"][1] * amplitude
        ])
        spatial = max(step for name, step, value in bounds if name == receiver
                      and value * budget <= denominator * amplitude)
        assert prepared <= prior["realized"] and spatial <= prior["realized"]
        expected[scope] = dict(grid=prior["joint"], prepared=prepared, spatial=spatial,
                               either=max(prepared, spatial), realized=prior["realized"])
    assert row["selected"] == expected
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    source, expected, raw, saved, continuous = provenance(spec)
    counts = {path: Counter() for path in ("im2col", "winograd")}
    issues = {path: Counter() for path in counts}
    pairs = {}
    witness = None
    outputs = source["active_outputs"]
    denom, size = spec["direction_denominator"], spec["range_lanes"]
    for row, case, parent, roots in zip(report["cases"], expected, saved, continuous, strict=True):
        assert all(row[field] == case[field] == parent[field]
                   for field in ("path", "bits", "family", "key"))
        path = case["path"]
        view = next(item for item in parent["views"] if item["group"] == size)
        if path == "im2col":
            bounds, copies = verify_direct(case, raw[tuple(case["key"])], outputs, size, view)
            assert row["inconsistent"] == copies
            counts[path]["prefixes"] += len(copies)
            counts[path]["inconsistent_prefixes"] += sum(value > 0 for value in copies)
            counts[path]["inconsistent_all_rounded"] += copies[-1] > 0
        else:
            assert row["inconsistent"] == []
            bounds = verify_winograd(case, raw[tuple(case["key"])], outputs, denom, size)
            counts[path]["prefixes"] += len(bounds) // 2
        expected_choices = compare_choices(row, view, bounds, roots, case, denom)
        for scope, choice in expected_choices.items():
            increase = choice["spatial"] - choice["prepared"]
            counts[path]["settings"] += 1
            counts[path]["spatial_better"] += increase > 0
            counts[path]["prepared_better"] += increase < 0
            counts[path]["issues_recovered"] += max(0, increase)
            counts[path]["oracle_gap"] += choice["realized"] > choice["either"]
            if increase > 0 and (witness is None or increase > witness["increase"]):
                witness = {key: case[key] for key in ("key", "path", "family", "bits")}
                witness.update(scope=scope, increase=increase, choices=choice)
        if case["bits"] == 8:
            choice = expected_choices["relu/64"]
            for method, narrow in choice.items():
                issues[path][method] += 2 * len(case["order"]) - narrow
            key = tuple(case["key"]), case["family"]
            pairs.setdefault(key, {})[path] = choice
    wins = {
        method: sum(4096 - 254 * (item["im2col"][method] - item["winograd"][method]) < 0
                    for item in pairs.values())
        for method in ("grid", "prepared", "spatial", "either", "realized")
    }
    result = dict(path_cases=len(expected), basis_checks=algebra(), paths=counts,
                  int8_relu_64_issues=issues, int8_pairs=len(pairs), direct_local_wins=wins,
                  witness=witness)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
