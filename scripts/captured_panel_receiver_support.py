"""Evaluate panel-conditioned support certificates on archived operands."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from captured_operator_receiver_cut import prepare, source_code
from captured_scale_receiver_frontier import dot, root_bound
from partial_gram_contrast import binary, decoded, integer_units
from probe_partial_gram_contrast import inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-panel-receiver-support-20261216/protocol.json"


def archive_cases(protocol, name):
    path = ROOT / protocol[name + "_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol[name + "_sha256"]
    with zipfile.ZipFile(path) as archive:
        if name == "global":
            return {tuple(row["key"]): row for row in json.loads(archive.read("cases.json"))["cases"]}
        rows = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
        return {tuple(row[field] for field in ("layer", "spatial_index", "group_size", "format", "mode")): row for row in rows}


def packed_panel(weights, unit, source, code, diagonal, norm_bound):
    vector = tuple(dot(row, code) * unit for row in weights)
    source2 = sum(scale * x * x for scale, x in zip(diagonal, source))
    code2 = sum(scale * q * q for scale, q in zip(diagonal, code))
    overlap = sum(scale * x * q for scale, x, q in zip(diagonal, source, code))
    alpha = overlap / code2 if code2 else F(0)
    residual2 = source2 - alpha * overlap
    observed2 = dot(vector, vector)
    assert residual2 >= 0 and observed2 <= norm_bound * code2
    return {"u": vector, "u2": observed2, "alpha": alpha, "r2": residual2,
            "q2": code2, "L": norm_bound}


def support_image(panel, direction, length2):
    if not panel["q2"]:
        return tuple(panel["L"] * v for v in direction), panel["L"] * length2
    coefficient = dot(panel["u"], direction) / panel["q2"]
    image = tuple(panel["L"] * v - coefficient * u for v, u in zip(direction, panel["u"]))
    return image, panel["L"] * length2 - coefficient * dot(panel["u"], direction)


def orthogonal(vector, z, s2):
    coeff = dot(vector, z) / s2
    return tuple(value - coeff * axis for value, axis in zip(vector, z))


def adverse(panels, center, z, s2, tau, cosine2, eps):
    directions = [center] + [panel["u"] for panel in panels]
    for candidate in directions:
        transverse = orthogonal(candidate, z, s2)
        length2 = dot(transverse, transverse)
        if not length2:
            continue
        radius = root_bound(s2 / length2, False)
        for sign in (-1, 1):
            v = tuple(sign * radius * x for x in transverse)
            direction = tuple(x - tau * y for x, y in zip(v, z))
            direction2 = dot(direction, direction)
            value = list(center)
            factors = []
            for panel in panels:
                image, squared = support_image(panel, direction, direction2)
                factor = root_bound(panel["r2"] / squared, False) if squared else F(0)
                factors.append(factor)
                for index, term in enumerate(image):
                    value[index] += factor * term
            inner = dot(value, z)
            norm2 = dot(value, value)
            if norm2 >= eps**2 and (inner < 0 or inner**2 < cosine2 * norm2 * s2):
                return {"transverse": list(map(str, v)), "factors": list(map(str, factors))}
    return None


def certify(panels, thresholds, eps):
    z = tuple(map(sum, zip(*(panel["u"] for panel in panels))))
    s2 = dot(z, z)
    assert s2 > 0
    center = tuple(sum(panel["alpha"] * value for panel, value in zip(panels, column))
                   for column in zip(*(panel["u"] for panel in panels)))
    center_dot = dot(center, z)
    center_perp = root_bound(s2 * dot(center, center) - center_dot**2, True)
    axial = F(center_dot)
    separate = center_perp
    panel_stats = []
    for panel in panels:
        projection = dot(panel["u"], z)
        removed = projection**2 / panel["q2"] if panel["q2"] else F(0)
        axial -= root_bound(panel["r2"] * (panel["L"] * s2 - removed), True)
        separate += root_bound(panel["r2"] * panel["L"] * s2, True)
        panel_stats.append((projection, root_bound(s2 * panel["u2"] - projection**2, True)))
    clamp = s2 >= eps**2 and axial >= eps * root_bound(s2, True)
    records = []
    for cosine, tau in thresholds:
        cone = center_perp - tau * center_dot
        for panel, (projection, perpendicular) in zip(panels, panel_stats):
            minimum = max(F(0), tau * abs(projection) - perpendicular)
            removed = minimum**2 / panel["q2"] if panel["q2"] else F(0)
            cone += root_bound(panel["r2"] * (panel["L"] * s2 * (1 + tau**2) - removed), True)
        accept = clamp and cone <= 0
        pass_separate = clamp and separate <= tau * axial
        obstruction = adverse(panels, center, z, s2, tau, cosine**2, eps) if clamp and not accept and not pass_separate else None
        records.append({"support_bound": str(cone), "support_accept": accept,
                        "separate_accept": pass_separate, "obstruction": obstruction})
    variants = [{name: str(value) for name, value in panel.items() if name != "u"} for panel in panels]
    return {"s2": str(s2), "axial": str(axial), "separate": str(separate), "clamp": clamp,
            "panels": variants, "decisions": records}


def evaluate(width, values, code, size, prepared, unit, thresholds, eps):
    scalar, diagonal = [], []
    for start in range(0, width, size):
        end = min(start + size, width)
        rows = prepared[start][0]
        source, candidate = values[start:end], code[start:end]
        scalar_bound, diag = prepared[start][1:]
        scalar.append(packed_panel(rows, unit, source, candidate, (F(1),) * len(source), scalar_bound))
        diagonal.append(packed_panel(rows, unit, source, candidate, diag, F(1)))
    return {"scalar": certify(scalar, thresholds, eps), "diagonal": certify(diagonal, thresholds, eps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    labels = archive_cases(protocol, "label")
    previous = archive_cases(protocol, "global")
    thresholds = tuple(tuple(map(F, pair)) for pair in protocol["cosines_and_tangents"])
    eps = F(protocol["epsilon"])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.jsonl").open("x") as output:
        for layer, matrix, sources, indices in inputs(ROOT):
            ints, exponent = integer_units(decoded(word) for row in matrix for word in row)
            width = len(sources[0])
            unit = binary(exponent)
            weight = tuple(ints[j:j + width] for j in range(0, len(ints), width))
            plans = {}
            for size in (128, 256):
                plans[size] = {}
                for first in range(0, width, size):
                    rows = tuple(row[first:first + size] for row in weight)
                    bounds, diagonal, _ = prepare(rows)
                    plans[size][first] = (rows, bounds["weighted-row-sum"] * unit**2,
                                          tuple(value * unit**2 for value in diagonal))
            for words, spatial in zip(sources, indices):
                source = tuple(map(decoded, words))
                for key, label in labels.items():
                    if key[:2] != (layer, spatial):
                        continue
                    assert F(previous[key]["observed2"]) == F(label["decoded2"])
                    code = source_code(source, *key[2:])
                    views = {str(size): evaluate(width, source, code, size, plan, unit, thresholds, eps)
                             for size, plan in plans.items()}
                    output.write(json.dumps({"key": key, "views": views}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
