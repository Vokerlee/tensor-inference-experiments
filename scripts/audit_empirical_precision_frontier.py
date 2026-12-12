"""Independently replay every threshold by scanning all saved row/mode scores.

No imports from the frontier producer or its incremental event implementation.
Parent observation certificates are retained, not recomputed in this readout.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-empirical-precision-transfer"
PARENT_DIGEST = "76c0dfce7680dfc171a995abe108150a315c92f0a9ed6722905a2126dbb05fc5"
BITS = (4, 6, 8, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report_bytes = (args.directory / "report.json").read_bytes()
    report = json.loads(report_bytes)
    assert report["status"] == "complete" and report["rows"] == 352
    assert report["parent"] == PARENT and report["parent_capsule_sha256"] == PARENT_DIGEST
    assert report["oracle_diagnostic_not_deployable_retuning"] is True
    for flag in ("final_network_quality_or_native_arithmetic_validated", "physical_energy_or_speed_validated",
                 "new_models_weights_sources_quantizer_passes_or_receiving_products"):
        assert report[flag] is False
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    parent_directory = ROOT / "reports/statistics" / PARENT
    raw = (parent_directory / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == PARENT_DIGEST
    manifest = json.loads((parent_directory / "manifest.json").read_text())
    assert manifest["capsule_sha256"] == PARENT_DIGEST
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest["members"].items())
        parent = json.loads(archive.read("report.json"))
        assert parent["status"] == "complete"
        assert json.loads(archive.read("audit.json"))["status"] == "passed"
        observations = archive.read(parent["statistics"])
        assert sha256(observations).hexdigest() == parent["statistics_sha256"]
    with np.load(io.BytesIO(observations), allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    saved = (args.directory / report["statistics"]).read_bytes()
    assert sha256(saved).hexdigest() == report["statistics_sha256"]
    with np.load(io.BytesIO(saved), allow_pickle=False) as archive:
        actions = {name: archive[name] for name in archive.files}
    for name in ("operators", "widths", "case_ids", "row_ids"):
        assert np.array_equal(actions[name], data[name])
    assert report["cases"] == parent["cases"] and report["bits"] == list(BITS)
    assert report["budgets"] == [str(F(value)) for value in parent["budgets"]]
    assert report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    limits = [F(value) ** 2 for value in report["budgets"]]
    assert len(report["families"]) == 8 and len(report["comparisons"]) == 16
    assert len(report["parent_policy_compatibility"]) == len(parent["policies"]) == 64
    families, all_choices = {}, {}
    states_checked = events_checked = 0
    expected_order = [(operator, name) for operator in range(4) for name in ("source", "diagonal")]
    assert [(family["operator"], family["score"]) for family in report["families"]] == expected_order
    for family in report["families"]:
        operator, name = family["operator"], family["score"]
        rows = [i for i in range(352) if data["operators"][i] == operator]
        assert rows == family["row_indices"]
        scores = [[F(value) for value in data[name + "_scores"][row]] for row in rows]
        errors = [[F(value) for value in data["targets"][row]] for row in rows]
        assert all(value >= 0 for matrix in (scores, errors) for row in matrix for value in row)
        thresholds = [None] + sorted({value for row in scores for value in row})
        assert len(thresholds) == len(family["states"])
        expected_choices = []
        for threshold, state in zip(thresholds, family["states"], strict=True):
            chosen = [3 if threshold is None else next((mode for mode in range(3) if row[mode] <= threshold), 3)
                      for row in scores]
            expected = {
                "threshold": None if threshold is None else str(threshold),
                "entered_events": 0 if threshold is None else sum(value <= threshold for row in scores for value in row),
                "tied_events": 0 if threshold is None else sum(value == threshold for row in scores for value in row),
                "action_counts": [chosen.count(mode) for mode in range(4)],
                "payload_bits": sum(int(data["widths"][row]) * BITS[mode] for row, mode in zip(rows, chosen, strict=True)),
                "unsafe_rows": [sum(mode != 3 and error[mode] > limit for error, mode in zip(errors, chosen, strict=True))
                                for limit in limits],
            }
            assert state == expected, (operator, name, threshold)
            expected_choices.append(chosen)
        key = f"actions_{operator}_{name}"
        assert family["decision_array"] == key
        assert actions[key].dtype == np.int8
        assert np.array_equal(actions[key], np.asarray(expected_choices, dtype=np.int8))
        families[operator, name] = family
        all_choices[operator, name] = expected_choices
        states_checked += len(thresholds)
        events_checked += len(rows) * 3
    assert set(actions) == {"operators", "widths", "case_ids", "row_ids"} | {
        family["decision_array"] for family in report["families"]
    }
    assert states_checked == report["threshold_states"] and events_checked == 2112
    comparison_order = [(operator, epsilon) for operator in range(4) for epsilon in report["budgets"]]
    assert [(record["operator"], record["epsilon"]) for record in report["comparisons"]] == comparison_order
    for comparison in report["comparisons"]:
        operator = comparison["operator"]
        budget = report["budgets"].index(comparison["epsilon"])
        rows = families[operator, "source"]["row_indices"]
        variants = {name: families[operator, name]["states"] for name in ("source", "diagonal")}
        risk = []
        for allowance in range(len(rows) + 1):
            record = {"allowed_unsafe_rows": allowance}
            for name, states in variants.items():
                record[name] = min(state["payload_bits"] for state in states if state["unsafe_rows"][budget] <= allowance)
            risk.append(record)
        costs = []
        for cost in sorted({state["payload_bits"] for states in variants.values() for state in states}):
            record = {"allowed_payload_bits": cost}
            for name, states in variants.items():
                values = [state["unsafe_rows"][budget] for state in states if state["payload_bits"] <= cost]
                record[name] = min(values) if values else None
            costs.append(record)
        assert comparison["by_risk"] == risk and comparison["by_cost"] == costs
        fixed_failures = [sum(F(data["targets"][row, mode]) > limits[budget] for row in rows) for mode in range(3)] + [0]
        fixed_costs = [sum(int(data["widths"][row]) * bits for row in rows) for bits in BITS]
        oracle = sum(int(data["widths"][row]) * BITS[next((mode for mode in range(3)
                     if F(data["targets"][row, mode]) <= limits[budget]), 3)] for row in rows)
        assert comparison["fixed_mode_unsafe_rows"] == fixed_failures
        assert comparison["fixed_mode_payload_bits"] == fixed_costs
        assert comparison["per_row_oracle_payload_bits"] == oracle
        for name, states in variants.items():
            minimum = min((i for i, state in enumerate(states) if state["unsafe_rows"][budget] == 0),
                          key=lambda i: (states[i]["payload_bits"], i))
            assert comparison[name + "_zero_violation_state"] == minimum
        first = all_choices[operator, "source"][comparison["source_zero_violation_state"]]
        second = all_choices[operator, "diagonal"][comparison["diagonal_zero_violation_state"]]
        assert comparison["different_zero_violation_rows"] == [row for row, a, b in zip(rows, first, second, strict=True) if a != b]
    for previous, compatibility in zip(parent["policies"], report["parent_policy_compatibility"], strict=True):
        operator, name = previous["held_out_operator"], previous["score"]
        family = families[operator, name]
        threshold = None if previous["multiplier"] is None else F(previous["epsilon"]) ** 2 / F(previous["multiplier"])
        index = 0 if threshold is None else sum(F(state["threshold"]) <= threshold for state in family["states"][1:])
        assert compatibility == {
            "decision_index": previous["decision_index"], "operator": operator, "score": name,
            "threshold": None if threshold is None else str(threshold), "state_index": index,
        }
        expected = data["decisions"][previous["decision_index"], family["row_indices"]]
        assert np.array_equal(expected, all_choices[operator, name][index])
    assert report["compatible_parent_policies"] == 64
    audit = {
        "status": "passed", "threshold_states": states_checked, "candidate_score_events": events_checked,
        "operator_score_families": 8, "matched_comparisons": 16, "parent_policies": 64,
        "report_sha256": sha256(report_bytes).hexdigest(), "statistics_sha256": sha256(saved).hexdigest(),
        "auditor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": "Independent exhaustive row/mode scans at every distinct threshold; atomic ties; all risk/cost controls",
        "scope": "Exact replay on saved empirical observations, not underlying numerical or final-task certification",
    }
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
