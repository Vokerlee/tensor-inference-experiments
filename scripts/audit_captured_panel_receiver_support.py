"""Independently verify per-panel support bounds and compatible adverse outputs."""

import argparse
import copy
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import subprocess
import zipfile

from audit_captured_operator_receiver_cut import prepared, products, reconstructed_code
from audit_partial_gram_contrast import BASE, FILES, fresh_inputs, value


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-panel-receiver-support-20261216/protocol.json"
DIGEST = "f213e2369e25d1f4fd41189fad3f8eada9639a7364f261285c9071f899a4bc55"


def upper_root(value):
    multiplier = 16777216
    step = F(isqrt(value.numerator * multiplier**2 // value.denominator), multiplier)
    return step if step**2 == value else step + F(1, multiplier)


def squares(vector):
    return products(vector, vector)


def archive_rows(protocol, prefix):
    path = ROOT / protocol[prefix + "_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol[prefix + "_sha256"]
    with zipfile.ZipFile(path) as archive:
        assert json.loads(archive.read("audit.json"))["status"] == "complete"
        if prefix == "global":
            data = json.loads(archive.read("cases.json"))["cases"]
            return {tuple(row["key"]): row for row in data}
        fields = ("layer", "spatial_index", "group_size", "format", "mode")
        data = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
        return {tuple(row[name] for name in fields): row for row in data}


def prep_panel(integer, base, candidate, source, metric, cap):
    denominator = max(q.denominator for q in candidate)
    code = [int(q * denominator) for q in candidate]
    output = tuple(F(products(row, code), base * denominator) for row in integer)
    gram00, gram01, gram11 = 0, 0, 0
    for w, x, q in zip(metric, source, candidate, strict=True):
        gram00 += w * x**2
        gram01 += w * x * q
        gram11 += w * q**2
    alpha = gram01 / gram11 if gram11 else F(0)
    leftover = gram00 - alpha * gram01
    assert leftover >= 0 and squares(output) <= cap * gram11
    return {"u": output, "u2": squares(output), "q2": gram11, "alpha": alpha, "r2": leftover, "L": cap}


def merge(panels):
    z = tuple(sum(row) for row in zip(*(panel["u"] for panel in panels)))
    center = tuple(sum(y * panel["alpha"] for y, panel in zip(row, panels, strict=True))
                   for row in zip(*(panel["u"] for panel in panels)))
    return z, center


def support_terms(panels, z, center, eps):
    total2 = squares(z)
    center_projection = products(z, center)
    center_side = upper_root(total2 * squares(center) - center_projection**2)
    minimum = center_projection
    separate = center_side
    parts = []
    for panel in panels:
        along = products(panel["u"], z)
        across = upper_root(total2 * panel["u2"] - along**2)
        longitudinal = F(0) if not panel["q2"] else along**2 / panel["q2"]
        diagonal = panel["L"] * total2
        minimum -= upper_root(panel["r2"] * (diagonal - longitudinal))
        separate += upper_root(panel["r2"] * diagonal)
        parts.append((along, across, diagonal))
    clamp = total2 >= eps**2 and minimum >= upper_root(total2) * eps
    return total2, center_projection, center_side, minimum, separate, parts, clamp


def validate_obstruction(record, panels, z, center, eps, cosine, tau):
    perpendicular = tuple(map(F, record["transverse"]))
    factors = tuple(map(F, record["factors"]))
    assert products(perpendicular, z) == 0 and squares(perpendicular) <= squares(z)
    direction = tuple(v - tau * axis for v, axis in zip(perpendicular, z, strict=True))
    length2 = squares(direction)
    witness = list(center)
    for panel, factor in zip(panels, factors, strict=True):
        correction = products(panel["u"], direction) / panel["q2"] if panel["q2"] else F(0)
        quadratic = panel["L"] * length2 - correction * products(panel["u"], direction)
        assert factor >= 0 and factor**2 * quadratic <= panel["r2"]
        for i, (axis, component) in enumerate(zip(direction, panel["u"], strict=True)):
            witness[i] += factor * (panel["L"] * axis - correction * component)
    w2 = squares(witness)
    overlap = products(witness, z)
    assert w2 >= eps**2 and (overlap < 0 or overlap**2 < cosine**2 * squares(z) * w2)


def validate(panels, record, eps, thresholds, labels):
    z, center = merge(panels)
    s2, central, side, axial, separate, parts, clamp = support_terms(panels, z, center, eps)
    assert tuple(F(record[key]) for key in ("s2", "axial", "separate")) == (s2, axial, separate)
    assert record["clamp"] == clamp
    actual_panels = [{key: F(value) for key, value in item.items()} for item in record["panels"]]
    assert actual_panels == [{key: value for key, value in panel.items() if key != "u"} for panel in panels]
    for index, (reported, (cosine, tau), label) in enumerate(zip(record["decisions"], thresholds, labels, strict=True)):
        assert cosine**2 * (1 + tau**2) == 1
        bound = side - tau * central
        for panel, terms in zip(panels, parts, strict=True):
            longitudinal, transverse, diagonal = terms
            least_overlap = max(tau * abs(longitudinal) - transverse, F(0))
            removed = least_overlap**2 / panel["q2"] if panel["q2"] else F(0)
            bound += upper_root(panel["r2"] * ((1 + tau**2) * diagonal - removed))
        assert F(reported["support_bound"]) == bound
        assert reported["support_accept"] == (clamp and bound <= 0)
        assert reported["separate_accept"] == (clamp and separate <= tau * axial)
        assert label or not (reported["support_accept"] or reported["separate_accept"]), index
        if reported["obstruction"] is not None:
            assert clamp and not reported["support_accept"] and not reported["separate_accept"]
            validate_obstruction(reported["obstruction"], panels, z, center, eps, cosine, tau)


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted panel record accepted")


def controls(panels, record, eps, thresholds, labels):
    broken = copy.deepcopy(record)
    broken["panels"].pop()
    reject(lambda: validate(panels, broken, eps, thresholds, labels))
    broken = copy.deepcopy(record)
    broken["decisions"][0]["support_bound"] = str(F(broken["decisions"][0]["support_bound"]) - 1)
    reject(lambda: validate(panels, broken, eps, thresholds, labels))
    broken = copy.deepcopy(record)
    broken["decisions"][0]["support_accept"] = not broken["decisions"][0]["support_accept"]
    reject(lambda: validate(panels, broken, eps, thresholds, [False] * len(labels)))


def hand_witness():
    panels = [dict(u=u, u2=squares(u), q2=F(1), alpha=F(1), r2=F(1, 16), L=squares(u))
              for u in ((F(1), F(0)), (F(-1, 2), F(0)))]
    z, center = merge(panels)
    eps = F(1, 4)
    _, _, _, axial, transverse, _, clamp = support_terms(panels, z, center, eps)
    assert clamp and axial == F(1, 4) and transverse == F(3, 16)
    assert transverse == F(3, 4) * axial
    # One merged observation with L=5/4 has the following tangent.
    tangent2 = F(119, 1024)
    assert tangent2 > eps**2 and F(7, 17) < F(4, 5)**2
    bogus = {"transverse": ["0", "0"], "factors": ["0", "0"]}
    reject(lambda: validate_obstruction(bogus, panels, z, center, eps, F(4, 5), F(3, 4)))
    return {"separate_cosine2": "16/25", "merged_compatible_cosine2": "7/17", "merged_tangent_norm2": str(tangent2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    for name, digest in FILES.items():
        assert sha256((ROOT / BASE / name).read_bytes()).hexdigest() == digest
    previous, global_results = archive_rows(protocol, "label"), archive_rows(protocol, "global")
    with (args.directory / "cases.jsonl").open() as stream:
        cases = {tuple(row["key"]): row for row in map(json.loads, stream)}
    assert set(previous) == set(global_results) == set(cases) and len(cases) == 96
    eps = F(protocol["epsilon"])
    thresholds = tuple(tuple(map(F, pair)) for pair in protocol["cosines_and_tangents"])
    summary = defaultdict(lambda: defaultdict(int))
    checked_controls = False
    for block in (0, 1, 2):
        layer = f"stages.0.blocks.{block}.mlp.fc2"
        matrix, sources, indices = fresh_inputs(block)
        rows = tuple(tuple(map(value, row)) for row in matrix)
        plans = {}
        for size in (128, 256):
            plans[size] = {first: prepared(tuple(row[first:first + size] for row in rows))
                           for first in range(0, len(rows[0]), size)}
        for words, spatial in zip(sources, indices):
            source = tuple(map(value, words))
            for key, case in cases.items():
                if key[:2] != (layer, spatial):
                    continue
                q = reconstructed_code(source, *key[2:])
                labels = previous[key]["labels"]["full"]["accept"]
                assert global_results[key]["observed2"] == previous[key]["decoded2"]
                for size, plan in plans.items():
                    for metric in ("scalar", "diagonal"):
                        panels = []
                        for first, (bounds, diagonal, _, integer, base) in plan.items():
                            partial = q[first:first + size]
                            h = [F(1)] * len(partial) if metric == "scalar" else diagonal
                            cap = bounds["weighted-row-sum"] if metric == "scalar" else F(1)
                            panels.append(prep_panel(integer, base, partial, source[first:first + size], h, cap))
                        record = case["views"][str(size)][metric]
                        assert record["s2"] == previous[key]["decoded2"]
                        validate(panels, record, eps, thresholds, labels)
                        if not checked_controls:
                            controls(panels, record, eps, thresholds, labels)
                            checked_controls = True
                        for index, row in enumerate(record["decisions"]):
                            data = summary[size, metric, str(thresholds[index][0])]
                            data["cases"] += 1
                            data["actual"] += int(labels[index])
                            data["clamp"] += int(record["clamp"])
                            for name in ("support_accept", "separate_accept", "obstruction"):
                                data[name] += int(bool(row[name]))
    report = [{"panel_size": key[0], "metric": key[1], "cosine": key[2], **value}
              for key, value in sorted(summary.items())]
    ledger = [{"panel_size": size, "panels": count, "bytes_per_output_row": 512 * count,
               "additional_bytes_vs_merged": 512 * (count - 1)} for size, count in ((128, 3), (256, 2))]
    audit = {"status": "complete", "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "protocol_sha256": DIGEST, "cases": len(cases), "summary": report, "ledger": ledger,
             "strict_witness": hand_witness(), "rejected_controls": protocol["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "summary"}))


if __name__ == "__main__":
    main()
