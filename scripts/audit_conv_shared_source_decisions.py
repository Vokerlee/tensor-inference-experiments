"""Verify feasible source-owner choices and exclude better subsets."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_shared_spatial_residual import WINDOWS, provenance


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-shared-source-decisions-20261216/protocol.json"
COPY_OWNER = tuple(pixel for window in WINDOWS for _, _, pixel in window)


def box_support(values, kernel, group):
    lower, upper = 0, 0
    for start in range(0, len(values), group):
        x = values[start:start + group]
        w = kernel[start:start + group]
        lo, hi = min(w), max(w)
        positive = sum(a for a in x if a > 0)
        negative = sum(x) - positive
        lower += 2 * (positive * lo + negative * hi)
        upper += 2 * (positive * hi + negative * lo)
    return lower, upper


def rebuild(case, raw, source, group):
    width = len(case["reference"])
    cap, residuals = [0] * width, [[0] * (4 * width) for _ in range(16)]
    benefit = [0] * 16
    for packet, (row, kernel, mask) in enumerate(block_inputs(
        raw, source["active_outputs"], case["family"], "im2col"
    )):
        header, delta = round_independently(row, case["bits"])
        origin = COPY_OWNER[packet]
        site = mask.index(1)
        benefit[origin] += 1
        assert header == case["records"][packet]["header"]
        for output, aligned in enumerate(kernel):
            coord = output * 4 + site
            _, maximum = box_support(row, aligned, group)
            cap[coord] += maximum
            lower, upper = box_support(delta, aligned, group)
            actual = 2 * sum(a * b for a, b in zip(delta, aligned, strict=True))
            assert actual == case["records"][packet]["error"][coord]
            fields = (upper, -lower, actual, -actual)
            for column, value in enumerate(fields):
                residuals[origin][4 * coord + column] += value
    return cap, residuals, benefit


def total(actions, mask):
    return [sum(row[column] for index, row in enumerate(actions) if mask & (1 << index))
            for column in range(len(actions[0]))]


def options(actions, gain, parity):
    """Enumerate a checkerboard half of the 4x4 source geometry."""
    selected = tuple(index for index in range(16) if (index // 4 + index % 4) % 2 == parity)
    result = []
    for subset in range(1 << len(selected)):
        indices = [position for bit, position in enumerate(selected) if subset & (1 << bit)]
        result.append((sum(gain[position] for position in indices), -len(indices), *(
            sum(actions[position][column] for position in indices)
            for column in range(len(actions[0]))
        )))
    return result


class ImprovementWitnesses:
    """Check that no feasible assignment improves either reported objective."""

    def __init__(self, actions, gain):
        self.left = options(actions, gain, 0)
        right = options(actions, gain, 1)
        self.indexes = []
        for column in zip(*right, strict=True):
            ordered = sorted((value, index) for index, value in enumerate(column))
            masks, thresholds = [0], []
            for value, index in ordered:
                thresholds.append(value)
                masks.append(masks[-1] | (1 << index))
            self.indexes.append((thresholds, masks))

    def feasible_better(self, conditions, copies, sources):
        def mask(field, cutoff):
            thresholds, choices = self.indexes[field]
            return choices[bisect_right(thresholds, cutoff)]

        # Negate a threshold on the positive reward via set complement.
        for left in self.left:
            more = ~mask(0, copies - left[0])
            equal_or_more = ~mask(0, copies - left[0] - 1)
            fewer = ~mask(1, -sources - left[1])
            improvement = more | (equal_or_more & fewer)
            for field, cap in conditions:
                improvement &= mask(2 + field, cap - left[2 + field])
                if not improvement:
                    break
            if improvement:
                return True
        return False


def expected_condition(values, stress, amplitude, denominator, actual):
    """Build the constraints using doubled preactivation units."""
    offset = 2 if actual else 0
    result = []
    for coord, source in enumerate(values):
        bias = -stress[coord // 4] if stress else 0
        z = source + bias
        ceiling = amplitude // denominator
        result.append((4 * coord + offset, ceiling - min(0, z)))
        if z * denominator > amplitude:
            result.append((4 * coord + offset + 1, ceiling))
    return result


def error_valid(actions, mask, original, stress, amplitude, budget):
    aggregate = total(actions, mask)
    for coord, reference in enumerate(original):
        bias = -stress[coord // 4] if stress else 0
        z = reference + bias
        if abs(max(0, z) - max(0, z + aggregate[4 * coord + 2])) * budget > amplitude:
            return False
    return True


def verify_candidate(candidate, actions, gain, constraints, checker=None):
    mask = candidate["mask"]
    assert isinstance(mask, int) and 0 <= mask < 2**16
    assert candidate["sources"] == mask.bit_count()
    assert candidate["copies"] == sum(value for index, value in enumerate(gain) if mask & (1 << index))
    vector = total(actions, mask)
    assert all(vector[field] <= cut for field, cut in constraints)
    if checker:
        assert not checker.feasible_better(constraints, candidate["copies"], candidate["sources"])


def controls(case, shape, raw, source, spec):
    z_cap, actions, gain = rebuild(case, raw, source, spec["range_lanes"])
    assert shape["gain"] == gain and sorted(shape["source_order"]) == list(range(16))
    first = {}
    for packet in case["order"]:
        first.setdefault(COPY_OWNER[packet], len(first))
    assert shape["source_order"] == list(first)
    reference = case["reference"]
    checker = ImprovementWitnesses(actions, gain)
    for scope, chosen in shape["selected"].items():
        receiver, denominator = scope.split("/")
        budget = int(denominator)
        stress = reference[1::4] if receiver == "threshold" else []
        certified = expected_condition(z_cap, stress, case["amplitude"], budget, False)
        actual = expected_condition(reference, stress, case["amplitude"], budget, True)
        verify_candidate(chosen["safe"], actions, gain, certified, checker)
        verify_candidate(chosen["realized"], actions, gain, actual, checker)
        prefixes = [0]
        for origin in shape["source_order"]:
            prefixes.append(prefixes[-1] | (1 << origin))
        feasible = []
        for mask in prefixes:
            vector = total(actions, mask)
            if all(vector[index] <= cap for index, cap in certified):
                feasible.append(mask)
        assert chosen["ordered"]["mask"] == feasible[-1]
        verify_candidate(chosen["ordered"], actions, gain, certified)
        assert all(error_valid(actions, choice["mask"], reference, stress, case["amplitude"], budget)
                   for choice in chosen.values())


def audit_main(spec, report):
    location = ROOT / spec["spatial_protocol"]
    assert sha256(location.read_bytes()).hexdigest() == spec["spatial_protocol_sha256"]
    data_file = ROOT / spec["spatial_evidence"]
    assert sha256(data_file.read_bytes()).hexdigest() == spec["spatial_evidence_sha256"]
    with zipfile.ZipFile(data_file) as artifact:
        spatial = json.loads(gzip.decompress(artifact.read("summary.json.gz")))["cases"]
    source, expected, raw, older, _ = provenance(json.loads(location.read_text()))
    old = {(tuple(row["key"]), row["bits"], row["family"], row["path"]): row for row in older}
    saved = {(tuple(row["key"]), row["bits"], row["family"], row["path"]): row for row in spatial}
    direct = [case for case in expected if case["path"] == "im2col"]
    counts, matched, skew = Counter(), Counter(), None
    issue, scale = Counter(), Counter()
    for case, record in zip(direct, report["cases"], strict=True):
        assert all(record[name] == case[name] for name in ("key", "bits", "family", "path"))
        controls(case, record, raw[tuple(case["key"])], source, spec)
        key = tuple(case["key"]), case["bits"], case["family"]
        historical = next(view for view in old[*key, "im2col"]["views"]
                          if view["group"] == spec["range_lanes"])
        assert set(record["selected"]) == set(historical["selected"])
        wino = saved[*key, "winograd"]["selected"]
        for scope, choices in record["selected"].items():
            legacy = historical["selected"][scope]
            baseline = legacy["independent"]
            exact, ordered, oracle = (choices[method]["copies"]
                                      for method in ("safe", "ordered", "realized"))
            counts["settings"] += 1
            counts["ordered_better_than_window_independent"] += ordered > baseline
            counts["ordered_worse_than_window_independent"] += ordered < baseline
            counts["safe_better_than_window_independent"] += exact > baseline
            counts["safe_worse_than_window_independent"] += exact < baseline
            counts["safe_better_than_ordered"] += exact > ordered
            counts["realized_better_than_window_prefix"] += oracle > legacy["realized"]
            counts["realized_worse_than_window_prefix"] += oracle < legacy["realized"]
            counts["safe_below_realized"] += exact < oracle
            counts["reuse_removes_active_scale_records"] += exact - choices["safe"]["sources"]
            extra = exact - baseline
            if extra > 0 and (skew is None or extra > skew["extra"]):
                skew = {name: case[name] for name in ("key", "family", "bits")}
                skew.update(scope=scope, before=baseline, extra=extra, choices=choices)
            if case["bits"] == 8 and scope == "relu/64":
                legacy_headers = len({COPY_OWNER[index] for index in case["order"][:baseline]})
                menu = {"legacy": (baseline, legacy_headers),
                        "ordered": (ordered, choices["ordered"]["sources"]),
                        "safe": (exact, choices["safe"]["sources"]),
                        "realized": (oracle, choices["realized"]["sources"])}
                w = wino[scope]["either"]
                issue["winograd"] += 32 - w
                for name, (narrow, headers) in menu.items():
                    issue[name] += 72 - narrow
                    for mode, metadata in (("inline", narrow), ("shared", headers)):
                        label = f"{name}/{mode}"
                        scale[label] += metadata
                        direct_minus = 4096 - 256 * (narrow - w) + 2 * (metadata - w)
                        matched[label] += direct_minus < 0
    return dict(cases=len(direct), counts=dict(counts), int8_issues=dict(issue),
                int8_scale_records=dict(scale), paired_direct_local_traffic_wins=dict(matched),
                witness=skew)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = audit_main(json.loads(protocol), report)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
