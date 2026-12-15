"""Independently verify compressed profiles by enumerating their moment vertices."""

import argparse
import copy
from fractions import Fraction as F
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/scale-profile-moment-cuts-20261216/protocol.json"
DIGEST = "8b047d6ec42bf6501aa0f538295b6807b564cbbdad1378cc99006cd644e4bc7c"


def moment_vertices(points, mass, moment):
    if not mass:
        return [()]
    vertices = [((point, mass),) for point in points if mass * point == moment]
    for left, right in combinations(points, 2):
        if mass * left < moment < mass * right:
            left_mass = (mass * right - moment) / (right - left)
            vertices.append(((left, left_mass), (right, mass - left_mass)))
    assert vertices
    return vertices


def objective(values, beta):
    return sum(weight * abs(beta - point) for point, weight in values)


def audit_profile(case, result):
    assert case["id"] == result["id"]
    buckets = [tuple(map(F, points)) for points in case["buckets"]]
    raw = [(F(point), F(weight)) for point, weight in case["profile"]]
    moments = [tuple(map(F, pair)) for pair in result["moments"]]
    expected = [(sum(weight for point, weight in raw if point in points),
                 sum(point * weight for point, weight in raw if point in points)) for points in buckets]
    assert moments == expected
    permitted = {point for points in buckets for point in points}
    cap, residual, threshold = (F(case[key]) for key in ("cap", "residual", "threshold"))
    endpoints = sorted({F(0), cap} | {point for point in permitted if point < cap})
    checks = endpoints + [(left + right) / 2 for left, right in zip(endpoints, endpoints[1:])]
    vertices = [moment_vertices(points, mass, moment) for points, (mass, moment) in zip(buckets, moments, strict=True)]
    profiles = [((F(0), residual),) + tuple(entry for bucket in chosen for entry in bucket)
                for chosen in product(*vertices)]
    bounds = {}
    for name, extremum in (("lower", min), ("upper", max)):
        values = [tuple(map(F, item)) for item in result[name + "_distribution"]]
        assert all(weight > 0 and point in permitted | {F(0)} for point, weight in values)
        assert sum(weight for point, weight in values if point == 0) == residual
        for points, (mass, moment) in zip(buckets, moments, strict=True):
            active = [(point, weight) for point, weight in values if point in points]
            assert sum(weight for _, weight in active) == mass
            assert sum(point * weight for point, weight in active) == moment
        for beta in checks:
            assert objective(values, beta) == extremum(objective(profile, beta) for profile in profiles)
        beta, loss = F(result[name]["beta"]), F(result[name]["loss"])
        assert 0 <= beta <= cap and objective(values, beta) == loss == min(objective(values, point) for point in endpoints)
        bounds[name] = values
    for beta in checks:
        possible_gap = sum(mass * (points[-1] - points[0]) / 2
                           for points, (mass, _) in zip(buckets, moments, strict=True)
                           if points[0] < beta < points[-1])
        lo, hi = (objective(bounds[name], beta) for name in ("lower", "upper"))
        assert 0 <= hi - lo <= possible_gap
    lower, upper = F(result["lower"]["loss"]), F(result["upper"]["loss"])
    decision = "accept-all" if upper <= threshold else "reject-all" if lower > threshold else "ambiguous"
    assert decision == case["decision"] == result["decision"], (case["id"], decision)
    return len(profiles), len(checks)


def audit_collision(spec, record):
    histories = []
    margin = F(spec["tolerance_squared"])
    for label in ("center", "endpoints"):
        reported = record[label]
        observed = tuple(map(F, reported["decoded"]))
        exact = tuple(map(F, reported["reference"]))
        mass = moment = F(0)
        decoded = [F(0), F(0)]
        reference = [F(0), F(0)]
        for partial in spec[label]:
            ratio, upper = F(partial["ratio"]), F(partial["norm_bound"])
            xy = tuple(map(F, partial["partial"]))
            assert sum(value**2 for value in xy) <= upper**2
            mass += ratio * upper
            moment += upper
            for index in range(2):
                decoded[index] += xy[index]
                reference[index] += ratio * xy[index]
        assert observed == tuple(decoded) and exact == tuple(reference)
        histories.append((observed, mass, moment))
        epsilon2 = F(spec["epsilon"]) ** 2
        decoded2, reference2 = (sum(value**2 for value in vector) for vector in (observed, exact))
        assert min(decoded2, reference2) >= epsilon2
        dot = sum(a * b for a, b in zip(observed, exact))
        squared_error = F(reported["error2"])
        cosine = 1 - squared_error / 2
        assert cosine >= 0 and dot >= 0 and dot**2 == cosine**2 * decoded2 * reference2
        assert (squared_error <= margin) == (label == "center")
    assert histories[0] == histories[1]


def audit_workload(spec, result):
    path = ROOT / spec["report"]
    index = ROOT / spec["index"]
    compressed = path.read_bytes()
    manifest = json.loads(index.read_text())
    relative = path.relative_to(index.parent).as_posix()
    record = next(entry for entry in manifest["files"] if entry["archive"] == relative)
    data = gzip.decompress(compressed)
    assert sha256(data).hexdigest() == record["payload_sha256"]
    assert sha256(compressed).hexdigest() == record["archive_sha256"] == result["archive_sha256"]
    archive = json.loads(data)
    calls = archive["calls"]
    assert result["calls"] == len(calls) == 12
    assert {row["source_identity"]["shape"][-1] for row in calls} == set(spec["k_values"])
    assert result["prefix_record_columns"] == archive["partial_storage"]["prefix_record_columns"]
    assert {tuple(sorted(row["case"]["product_chain"])) for row in calls} == {tuple(result["stored_partial_chain_fields"])}
    assert len(result["layouts"]) == 6
    for layout in result["layouts"]:
        k = layout["k"]
        per_context = {"exact-partials": 6 * (k // 256), "four-buckets": 4 * 8, "eight-buckets": 8 * 8}[layout["layout"]]
        assert layout["metadata_bytes"] == per_context * 8192
        per_row = (128 * 2 + per_context) * 32
        count = layout["max_m_rows"]
        assert count * per_row <= 2**21 < (count + 1) * per_row


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted moment certificate accepted")


def controls(profiles, reports, spec, collision):
    broken = copy.deepcopy(reports["sparse-native-alphabet"])
    broken["lower_distribution"] = [["2", "3"]]
    reject(lambda: audit_profile(profiles["sparse-native-alphabet"], broken))
    broken = copy.deepcopy(reports["cap-outside-buckets"])
    broken["moments"][0][1] = "0"
    reject(lambda: audit_profile(profiles["cap-outside-buckets"], broken))
    broken = copy.deepcopy(reports["ambiguous-power-of-two"])
    broken["decision"] = "accept-all"
    reject(lambda: audit_profile(profiles["ambiguous-power-of-two"], broken))
    broken = copy.deepcopy(collision)
    broken["endpoints"]["decoded"][0] = "3"
    reject(lambda: audit_collision(spec, broken))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    report = json.loads((args.directory / "cases.json").read_text())
    profiles = {case["id"]: case for case in protocol["profiles"]}
    records = {case["id"]: case for case in report["envelopes"]}
    assert set(records) == set(profiles) and len(records) == len(report["envelopes"])
    checked = [audit_profile(case, records[name]) for name, case in profiles.items()]
    spec = protocol["normalized_output_collision"]
    collision = report["collision"]
    audit_collision(spec, collision)
    audit_workload(protocol["archived_workload"], report["archived_workload"])
    controls(profiles, records, spec, collision)
    result = {
        "status": "complete",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": DIGEST,
        "profiles": len(records),
        "moment_vertices": sum(value[0] for value in checked),
        "candidate_offsets": sum(value[1] for value in checked),
        "decisions": {name: record["decision"] for name, record in records.items()},
        "collision": collision,
        "archived_workload": report["archived_workload"],
        "rejected_controls": protocol["controls"],
    }
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
