"""Compare complete empirical precision frontiers on immutable saved observations.

Thresholds are annotated and selected with labels: this is an oracle information
diagnostic, not deployment calibration, independent confirmation or certification.
No new weights, sources, quantizer passes or receiving products are needed.
"""

import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from empirical_precision_frontier import BITS, enumerate_thresholds, matched_frontiers
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-empirical-precision-transfer"
PARENT_SHA256 = "76c0dfce7680dfc171a995abe108150a315c92f0a9ed6722905a2126dbb05fc5"


def load_observations():
    directory = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA256
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha256(archive.read(name)).hexdigest() == digest
        parent = json.loads(archive.read("report.json"))
        assert parent["status"] == "complete"
        assert json.loads(archive.read("audit.json"))["status"] == "passed"
        data = archive.read(parent["statistics"])
        assert sha256(data).hexdigest() == parent["statistics_sha256"]
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return parent, {name: arrays[name] for name in arrays.files}


def fixed_controls(targets, widths, epsilon):
    limit = Fraction(epsilon) ** 2
    targets = [[Fraction(value) for value in row] for row in targets]
    oracle = [next((mode for mode in range(3) if row[mode] <= limit), 3) for row in targets]
    return {
        "fixed_mode_unsafe_rows": [sum(row[mode] > limit for row in targets) for mode in range(3)] + [0],
        "fixed_mode_payload_bits": [sum(int(width) * bits for width in widths) for bits in BITS],
        "per_row_oracle_payload_bits": sum(int(width) * BITS[mode] for width, mode in zip(widths, oracle, strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "empirical_precision_frontier.py",
        "experiment_evidence.py", "array_evidence_audit.py",
    ))
    parent, data = load_observations()
    assert parent["rows"] == len(data["targets"]) == 352
    assert parent["bits"] == list(BITS)
    budgets = [str(Fraction(value)) for value in parent["budgets"]]
    assert budgets == ["1/200", "1/100", "1/50", "1/20"]
    report = {
        "status": "running", "scope": __doc__, **provenance,
        "parent": PARENT, "parent_capsule_sha256": PARENT_SHA256,
        "budgets": budgets, "bits": list(BITS), "rows": 352,
        "oracle_diagnostic_not_deployable_retuning": True,
        "final_network_quality_or_native_arithmetic_validated": False,
        "physical_energy_or_speed_validated": False,
        "payload_scope": "Logical source bits only, before all observation, buffering, packing and physical costs",
        "new_models_weights_sources_quantizer_passes_or_receiving_products": False,
        "families": [], "comparisons": [], "parent_policy_compatibility": [],
        "cases": parent["cases"],
    }
    save_report(args.output / "report.json", report)
    arrays = {name: data[name] for name in ("operators", "widths", "case_ids", "row_ids")}
    families = {}
    for operator in sorted(set(data["operators"].tolist())):
        rows = np.flatnonzero(data["operators"] == operator)
        for name in ("source", "diagonal"):
            states, decisions = enumerate_thresholds(data[name + "_scores"][rows], data["targets"][rows], data["widths"][rows], budgets)
            key = f"actions_{operator}_{name}"
            arrays[key] = np.asarray(decisions, dtype=np.int8)
            record = {
                "operator": operator, "score": name, "row_indices": rows.tolist(),
                "decision_array": key, "states": states,
            }
            families[operator, name] = record
            report["families"].append(record)
        source = families[operator, "source"]
        diagonal = families[operator, "diagonal"]
        for budget, epsilon in enumerate(budgets):
            comparison = {
                "operator": operator, "epsilon": epsilon,
                **fixed_controls(data["targets"][rows], data["widths"][rows], epsilon),
                **matched_frontiers(source["states"], diagonal["states"], len(rows), budget),
            }
            for name in ("source", "diagonal"):
                states = families[operator, name]["states"]
                index = min((i for i, state in enumerate(states) if state["unsafe_rows"][budget] == 0),
                            key=lambda i: (states[i]["payload_bits"], i))
                comparison[name + "_zero_violation_state"] = index
            first = arrays[source["decision_array"]][comparison["source_zero_violation_state"]]
            second = arrays[diagonal["decision_array"]][comparison["diagonal_zero_violation_state"]]
            comparison["different_zero_violation_rows"] = rows[first != second].tolist()
            report["comparisons"].append(comparison)
            print(json.dumps({
                "operator": operator, "epsilon": epsilon,
                "zero_violation_frontier": comparison["by_risk"][0],
                "per_row_oracle_payload_bits": comparison["per_row_oracle_payload_bits"],
                "different_zero_violation_rows": comparison["different_zero_violation_rows"],
            }), flush=True)
    for policy in parent["policies"]:
        family = families[policy["held_out_operator"], policy["score"]]
        factor = policy["multiplier"]
        threshold = None if factor is None else Fraction(policy["epsilon"]) ** 2 / Fraction(factor)
        thresholds = [Fraction(state["threshold"]) for state in family["states"][1:]]
        index = 0 if threshold is None else bisect_right(thresholds, threshold)
        parent_actions = data["decisions"][policy["decision_index"], family["row_indices"]]
        assert np.array_equal(arrays[family["decision_array"]][index], parent_actions)
        report["parent_policy_compatibility"].append({
            "decision_index": policy["decision_index"], "operator": policy["held_out_operator"],
            "score": policy["score"], "threshold": None if threshold is None else str(threshold),
            "state_index": index,
        })
    filename = "frontiers.npz"
    np.savez_compressed(args.output / filename, **arrays)
    report.update(status="complete", statistics=filename,
                  statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(),
                  threshold_states=sum(len(family["states"]) for family in report["families"]),
                  compatible_parent_policies=len(report["parent_policy_compatibility"]))
    assert report["compatible_parent_policies"] == 64
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
