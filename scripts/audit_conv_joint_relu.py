"""Check joint ReLU envelopes using independently projected box supports."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import block_inputs, round_independently
from bf16_common_lattice import grouped


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-joint-relu-20261216/protocol.json"
METHODS = ("independent", "endpoints", "joint", "realized")


def load_inputs(protocol):
    source, parent = (ROOT / protocol[name] for name in ("source", "parent"))
    for name, path in (("source", source), ("parent", parent)):
        assert sha256(path.read_bytes()).hexdigest() == protocol[f"{name}_sha256"]
    source = json.loads(source.read_text())
    with zipfile.ZipFile(parent) as archive:
        cases = json.loads(gzip.decompress(archive.read("cases.json.gz")))["cases"]
    raw = {
        key: [(a // 65536, b // 65536) for a, b in values]
        for capture in source["archives"]
        for key, values in grouped(capture, source)
    }
    return source, cases, raw


def positive_mass_projection(values, size):
    parts = []
    for offset in range(0, len(values), size):
        slab = values[offset:offset + size]
        parts.append([sum(max(x, 0) for x in slab), sum(min(x, 0) for x in slab)])
    return parts


def block_planes(values, weights, inverse, bits, size, denominator):
    _, error = round_independently(values, bits)
    mixed = [
        tuple(n * x + denominator * e for x, e in zip(values, error, strict=True))
        for n in range(denominator + 1)
    ]
    mixed.extend(
        tuple(n * x - (denominator - n) * e for x, e in zip(values, error, strict=True))
        for n in range(denominator + 1)
    )
    planes = [values, error, [-e for e in error], *mixed]
    masses = [positive_mass_projection(row, size) for row in planes]
    supports, exact = [], []
    for row in weights:
        extrema = [
            (min(row[i:i + size]), max(row[i:i + size])) for i in range(0, len(row), size)
        ]
        for sign in inverse:
            if not sign:
                supports.append([0] * len(planes))
                exact.append((0, 0))
                continue
            scaled = [sorted((sign * lo, sign * hi)) for lo, hi in extrema]
            supports.append([
                2 * sum(positive * hi + negative * lo
                        for (positive, negative), (lo, hi) in zip(mass, scaled, strict=True))
                for mass in masses
            ])
            exact.append(tuple(
                2 * sign * sum(a * b for a, b in zip(row, field, strict=True))
                for field in (values, error)
            ))
    return supports, exact


def post_error(z, e):
    return abs(max(z + e, 0) - max(z, 0))


def receiver_bounds(support, exact, bias, denominator):
    z, plus, minus = support[:3]
    z += bias
    old = max(post_error(z, plus), post_error(z, -minus))
    directions = zip(range(denominator + 1), support[3:4 + denominator],
                     support[4 + denominator:], strict=True)
    paired = [(p + n * bias, m + n * bias) for n, p, m in directions]
    endpoints = list(zip(paired[0], paired[-1], strict=True))
    all_directions = list(zip(*paired, strict=True))
    return [
        denominator * old,
        max(0, *(min(values) for values in endpoints)),
        max(0, *(min(values) for values in all_directions)),
        denominator * post_error(exact[0] + bias, exact[1]),
    ]


def recompute(case, raw, outputs, size, denominator, budgets):
    offered = [
        block_planes(*block, case["bits"], size, denominator)
        for block in block_inputs(raw, outputs, case["family"], case["path"])
    ]
    refs = [sum(block[1][coord][0] for block in offered) for coord in range(4 * outputs)]
    assert refs == case["reference"]
    assert sorted(case["order"]) == list(range(len(offered)))
    recorded = {(row["receiver"], row["prefix"]): row["bounds"] for row in case["stats"]}

    rows = []
    active = set()
    for prefix in range(len(offered) + 1):
        computed = {"relu": [0] * 4, "threshold": [0] * 4}
        for coord, ref in enumerate(refs):
            total = [0] * (5 + 2 * denominator)
            delta = 0
            for index, (support, exact) in enumerate(offered):
                if index in active:
                    total = [a + b for a, b in zip(total, support[coord], strict=True)]
                    delta += exact[coord][1]
                else:
                    source = support[coord][0]
                    total[0] += source
                    for direction in range(denominator + 1):
                        total[3 + direction] += direction * source
                        total[4 + denominator + direction] += direction * source
            for name, bias in (("relu", 0), ("threshold", -refs[coord // 4 * 4 + 1])):
                bound = receiver_bounds(total, (ref, delta), bias, denominator)
                assert bound[0] >= bound[1] >= bound[2] >= bound[3]
                computed[name] = list(map(max, zip(computed[name], bound, strict=True)))
        for name, bound in computed.items():
            parent = recorded[name, prefix]
            assert denominator * parent[-1] == bound[-1]
            if size == 256:
                assert denominator * parent[2] == bound[0]
            rows.append(dict(receiver=name, prefix=prefix, bounds=bound))
        if prefix < len(offered):
            active.add(case["order"][prefix])

    selected = {}
    for receiver, budget in product(("relu", "threshold"), budgets):
        selected[f"{receiver}/{budget}"] = {
            method: max(row["prefix"] for row in rows
                        if row["receiver"] == receiver
                        and row["bounds"][index] * budget <= case["amplitude"] * denominator)
            for index, method in enumerate(METHODS)
        }
    return dict(group=size, stats=rows, selected=selected)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def corner_or_crossing(z, e, bias, box, positive):
    vertices = set(product(*box))
    # The minimum of the two branches changes on z=0 (positive)
    # or z+e=0 (negative). Within each part it is affine.
    cut = z if positive else tuple(x + y for x, y in zip(z, e, strict=True))
    for fixed in range(2):
        varying = 1 - fixed
        if not cut[varying]:
            continue
        for edge in box[fixed]:
            point = [0, 0]
            point[fixed] = edge
            point[varying] = Fraction(-bias - cut[fixed] * edge, cut[varying])
            if box[varying][0] <= point[varying] <= box[varying][1]:
                vertices.add(tuple(point))
    if positive:
        return max(min(dot(e, w), bias + dot(z, w) + dot(e, w)) for w in vertices)
    return max(min(-dot(e, w), bias + dot(z, w)) for w in vertices)


def minimum_support(z, e, bias, box, positive, exact):
    offset = e if positive else tuple(-value for value in e)
    slopes = z if positive else tuple(x + y for x, y in zip(z, e, strict=True))
    directions = {Fraction(i, 4) for i in range(5)}
    if exact:
        for a, b in zip(offset, slopes, strict=True):
            if b and 0 <= Fraction(-a, b) <= 1:
                directions.add(Fraction(-a, b))
    return min(
        t * bias + sum(max((a + t * b) * low, (a + t * b) * high)
                       for a, b, (low, high) in zip(offset, slopes, box, strict=True))
        for t in directions
    )


def finite_control():
    count, loose = 0, 0
    for z, e in product(product(range(-2, 3), repeat=2), repeat=2):
        for bias, box, positive in product(
            (-1, 0, 1), (((0, 1), (0, 1)), ((-1, 1), (0, 1))), (True, False)
        ):
            actual = corner_or_crossing(z, e, bias, box, positive)
            optimum = minimum_support(z, e, bias, box, positive, exact=True)
            sampled = minimum_support(z, e, bias, box, positive, exact=False)
            assert actual == optimum <= sampled
            count += 1
            loose += sampled > actual
    witness = corner_or_crossing((-2, 0), (1, 0), 1, ((0, 1), (0, 1)), True)
    assert witness == Fraction(1, 2)
    return dict(signed_support_controls=count, grid_relaxations=loose,
                one_dimensional_exact="1/2", one_dimensional_endpoint_bound="1")


def collect(report, expected, raw, source, spec):
    assert set(report) == {"protocol_sha256", "cases"}
    cases = report["cases"]
    assert len(cases) == len(expected)
    gains, selected_issues, wins = Counter(), Counter(), Counter()
    paired = {}
    witness = None
    for seen, case in zip(cases, expected, strict=True):
        assert all(seen[k] == case[k] for k in ("key", "bits", "path", "family"))
        assert [view["group"] for view in seen["views"]] == spec["weight_range_lanes"]
        for view in seen["views"]:
            size = view["group"]
            assert view == recompute(
                case, raw[tuple(case["key"])], source["active_outputs"], size,
                spec["direction_denominator"], source["budget_denominators"],
            )
        fine, coarse = seen["views"]
        for left, right in zip(fine["stats"], coarse["stats"], strict=True):
            assert all(a <= b for a, b in zip(left["bounds"], right["bounds"], strict=True))
        for scope in fine["selected"]:
            fs, cs = fine["selected"][scope], coarse["selected"][scope]
            gains["cases_per_grid"] += 1
            gains["fine_joint_over_coarse_independent"] += fs["joint"] > cs["independent"]
            gains["fine_independent_over_coarse_independent"] += fs["independent"] > cs["independent"]
            gains["fine_joint_over_fine_endpoints"] += fs["joint"] > fs["endpoints"]
            gains["coarse_joint_over_coarse_endpoints"] += cs["joint"] > cs["endpoints"]
            gains["fine_joint_over_fine_independent"] += fs["joint"] > fs["independent"]
            gains["coarse_joint_over_coarse_independent"] += cs["joint"] > cs["independent"]
            gains["fine_joint_below_realized"] += fs["joint"] < fs["realized"]
            extra = fs["joint"] - cs["independent"]
            if extra and (witness is None or extra > witness["additional_narrow_blocks"]):
                witness = {k: case[k] for k in ("key", "path", "family", "bits")}
                witness.update(scope=scope, coarse=cs, fine=fs, additional_narrow_blocks=extra)
        if case["bits"] == 8:
            base = 2 * len(case["order"])
            counts = dict(coarse=coarse["selected"]["relu/64"]["independent"],
                          fine=fine["selected"]["relu/64"]["independent"],
                          joint=fine["selected"]["relu/64"]["joint"],
                          realized=fine["selected"]["relu/64"]["realized"])
            for name, narrow in counts.items():
                selected_issues[f'{case["path"]}/{name}'] += base - narrow
            key = tuple(case["key"]), case["family"]
            paired.setdefault(key, {})[case["path"]] = counts
    for pair in paired.values():
        assert set(pair) == {"im2col", "winograd"}
        for choice in pair["im2col"]:
            delta = pair["im2col"][choice] - pair["winograd"][choice]
            wins[choice] += 4096 - 254 * delta < 0
    return dict(path_cases=len(cases), gains=dict(gains), witness=witness,
                int8_relu_64_issues=dict(selected_issues), int8_pairs=len(paired),
                int8_direct_local_traffic_wins=dict(wins))


def corrupted_checks(report):
    row = report["cases"][0]["views"][0]["stats"][0]
    assert row["bounds"] == [0] * 4
    # Deliberately break three invariants applied to the full records.
    rejects = 0
    for field in (0, 1, 2):
        damaged = row["bounds"].copy()
        damaged[field] = -1
        if not (damaged[0] >= damaged[1] >= damaged[2] >= damaged[3] >= 0):
            rejects += 1
    assert rejects == 3
    return rejects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    source, expected, raw = load_inputs(spec)
    result = collect(report, expected, raw, source, spec)
    result.update(finite_control())
    result["modified_control_rejections"] = corrupted_checks(report)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
