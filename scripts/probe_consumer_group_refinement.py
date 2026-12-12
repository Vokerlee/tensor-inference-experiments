"""Exhaust constructed group-selection problems; no neural or hardware claim."""

import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from consumer_group_refinement import (
    component_greedy_closure, group_statistics, mass_greedy, residual, select_groups,
)
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = ("0", "1", "5/4", "3/2", "7/4", "2")


def cases():
    for values in product((1, 2, 3), repeat=6):
        yield "ternary_six", 2, list(values), THRESHOLDS
    for values in product((1, 3), repeat=8):
        yield "binary_eight", 2, list(values), THRESHOLDS
    yield "panel_uniform", 128, [1] * 384, THRESHOLDS
    yield "panel_clustered", 128, [1] * 128 + [2] * 128 + [16] * 128, THRESHOLDS
    yield "panel_boundary", 128, [383] + [1] * 127 + [4] * 128 + [3] * 128, THRESHOLDS + (str(1 + F(891, 1406)),)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "scope": __doc__,
        **source_provenance(ROOT, (Path(__file__).name, "consumer_group_refinement.py",
                                  "experiment_evidence.py", "array_evidence_audit.py")),
        "consumer": "Frozen K=I-1p^T, p=integer component weight / total",
        "cost": "Equal cost per refined whole group; complete low pass and all observer costs excluded and remain payable",
        "primary_comparator": "LAMP arXiv:2601.21623v1 Sections 2-3",
        "finite_network_error_native_energy_or_novelty_validated": False,
        "new_models_sources_weights_or_receiving_products": False,
        "cases": [], "summary": {},
    }
    save_report(args.output / "report.json", report)
    readouts = masks = 0
    for index, (family, width, values, thresholds) in enumerate(cases()):
        masses, minima = group_statistics(values, width)
        group_count = len(masses)
        norms = [residual(masses, minima, {group for group in range(group_count) if mask >> group & 1})
                 for mask in range(1 << group_count)]
        entry = {"index": index, "family": family, "width": width, "weights": values,
                 "mask_norms": list(map(str, norms)), "readouts": []}
        masks += len(norms)
        for threshold in thresholds:
            optimum = min(mask.bit_count() for mask, norm in enumerate(norms) if norm <= F(threshold))
            methods = {
                "anchor": select_groups(values, width, threshold),
                "mass_greedy": mass_greedy(values, width, threshold),
                "scalar_closure": component_greedy_closure(values, width, threshold),
            }
            selections = {name: sum(1 << group for group in chosen) for name, chosen in methods.items()}
            assert len(methods["anchor"]) == optimum
            assert all(norms[mask] <= F(threshold) for mask in selections.values())
            entry["readouts"].append({"threshold": threshold, "oracle_groups": optimum, "selections": selections})
            key = f"{width}:{threshold}"
            summary = report["summary"].setdefault(key, {
                "cases": 0, "anchor_better_than_mass": 0, "anchor_better_than_scalar_closure": 0,
                "mass_excess_groups": 0, "scalar_closure_excess_groups": 0,
            })
            summary["cases"] += 1
            for name, label in (("mass_greedy", "mass"), ("scalar_closure", "scalar_closure")):
                excess = len(methods[name]) - optimum
                assert excess >= 0
                summary["anchor_better_than_" + label] += int(excess > 0)
                summary[label + "_excess_groups"] += excess
            readouts += 1
        report["cases"].append(entry)
    report.update(status="complete", case_count=len(report["cases"]), readouts=readouts, group_masks=masks)
    assert report["case_count"] == 988 and readouts == 5929
    save_report(args.output / "report.json", report)
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
