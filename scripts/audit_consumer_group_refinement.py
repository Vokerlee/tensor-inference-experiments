"""Check every norm using literal integer matrix rows, independently of the core."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw = (args.directory / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["status"] == "complete" and len(report["cases"]) == report["case_count"] == 988
    assert report["finite_network_error_native_energy_or_novelty_validated"] is False
    assert report["new_models_sources_weights_or_receiving_products"] is False
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    expected = [("ternary_six", 2, list(v)) for v in product((1, 2, 3), repeat=6)]
    expected += [("binary_eight", 2, list(v)) for v in product((1, 3), repeat=8)]
    expected += [("panel_uniform", 128, [1] * 384),
                 ("panel_clustered", 128, [1] * 128 + [2] * 128 + [16] * 128),
                 ("panel_boundary", 128, [383] + [1] * 127 + [4] * 128 + [3] * 128)]
    summary = {}
    masks_checked = readouts_checked = 0
    for index, (entry, specification) in enumerate(zip(report["cases"], expected, strict=True)):
        family, width, weights = specification
        assert (entry["family"], entry["width"], entry["weights"], entry["index"]) == (family, width, weights, index)
        total, size = sum(weights), len(weights)
        groups = size // width
        matrix = [[abs((total if row == column else 0) - weights[column])
                   for column in range(size)] for row in range(size)]
        norms = []
        for mask in range(1 << groups):
            columns = [column for column in range(size) if not (mask >> (column // width) & 1)]
            norms.append(F(max(sum(row[column] for column in columns) for row in matrix), total))
        assert entry["mask_norms"] == list(map(str, norms))
        masks_checked += len(norms)
        order = sorted(range(size), key=lambda column: (-weights[column], column))
        row_sums = [sum(row) for row in matrix]
        prefix_norms = [F(max(row_sums), total)]
        for column in order:
            row_sums = [value - row[column] for value, row in zip(row_sums, matrix, strict=True)]
            prefix_norms.append(F(max(row_sums), total))
        thresholds = ["0", "1", "5/4", "3/2", "7/4", "2"]
        if family == "panel_boundary":
            thresholds.append(str(1 + F(891, 1406)))
        assert [r["threshold"] for r in entry["readouts"]] == thresholds
        masses = [sum(weights[start:start + width]) for start in range(0, size, width)]
        for readout in entry["readouts"]:
            threshold = F(readout["threshold"])
            optimum = min(mask.bit_count() for mask, value in enumerate(norms) if value <= threshold)
            assert readout["oracle_groups"] == optimum
            selections = readout["selections"]
            assert set(selections) == {"anchor", "mass_greedy", "scalar_closure"}
            assert all(isinstance(mask, int) and 0 <= mask < 1 << groups and norms[mask] <= threshold for mask in selections.values())
            assert selections["anchor"].bit_count() == optimum
            greedy = 0
            for group in sorted(range(groups), key=lambda group: (-masses[group], group)):
                if norms[greedy] <= threshold:
                    break
                greedy |= 1 << group
            assert selections["mass_greedy"] == greedy
            prefix = next(i for i, value in enumerate(prefix_norms) if value <= threshold)
            closure = sum(1 << group for group in {column // width for column in order[:prefix]})
            assert selections["scalar_closure"] == closure
            if threshold < 1:
                assert optimum == groups
            key = f"{width}:{readout['threshold']}"
            record = summary.setdefault(key, {
                "cases": 0, "anchor_better_than_mass": 0, "anchor_better_than_scalar_closure": 0,
                "mass_excess_groups": 0, "scalar_closure_excess_groups": 0,
            })
            record["cases"] += 1
            for name, label in (("mass_greedy", "mass"), ("scalar_closure", "scalar_closure")):
                excess = selections[name].bit_count() - optimum
                assert excess >= 0
                record["anchor_better_than_" + label] += int(excess > 0)
                record[label + "_excess_groups"] += excess
            readouts_checked += 1
    assert summary == report["summary"]
    assert masks_checked == report["group_masks"] and readouts_checked == report["readouts"] == 5929
    audit = {"status": "passed", "cases": 988, "readouts": readouts_checked, "group_masks": masks_checked,
             "report_sha256": sha256(raw).hexdigest(), "auditor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
             "method": "Literal absolute integer matrix row sums for every group mask and scalar prefix; no core or producer imports",
             "scope": "Constructed frozen-objective optimization, not numerical neural accuracy or hardware energy"}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
