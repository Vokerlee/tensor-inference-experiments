"""Replay a source-bound filter catalogue on existing frozen input manifests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from filter_catalogue import canonical
from filter_catalogue_runtime import algorithm_cost, prepared_sources, validate_algorithms
from probe_single_mix_filter import imported_sources, load_source
from single_mix_filter import filter_menu
from temporal_source_screen import encode_source

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=(128, 256), default=256)
    parser.add_argument("--source-mib", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source_mib < 1:
        parser.error("positive per-source budget required")
    provenance = source_provenance(ROOT, imported_sources())
    manifest = json.loads(args.manifest.read_text())
    catalogue = json.loads(args.catalogue.read_text())
    if manifest.get("schema") != 1 or not manifest.get("sources"):
        raise ValueError("a nonempty version1 source manifest is required")
    if catalogue.get("schema") != 1 or catalogue.get("status") != "complete":
        raise ValueError("a complete version1 catalogue is required")
    algorithms = catalogue["algorithms"]
    validate_algorithms(algorithms)
    forms = sorted({canonical(term["source"]) for algorithm in algorithms for term in algorithm["terms"]})
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        schema=1, status="running", **provenance,
        catalogue_sha256=digest(args.catalogue), manifest_sha256=digest(args.manifest),
        activation_bits=8, source_block=args.block, weight_code_bound=63,
        weights_measured=False, forms=forms, algorithms=algorithms, operators=[],
        limits=[
            "Frozen A8/POT sources; W7 and common per-output tap scales assumed, not measured.",
            "Active source exponent spread<=1, transformed codes fit127, every prefix bound<2^24.",
            "Catalogue argmin is not an executed mode when the previous menu is cheaper/equal.",
            "Prepared banks, guards, buffering, compaction and reconstruction remain unpaid.",
            "INT8 K256/N128 is a hardware proposal; counts are not measured energy or cycles.",
            "No new model, weight loading, capture or changed-state quality evaluation.",
        ],
    )
    save_report(args.output / "report.json", report)
    for index, source in enumerate(manifest["sources"]):
        values = load_source(args.input_root, source, args.source_mib * 1024**2)
        if values is None:
            raise ValueError("catalogue replay requires at least one native output pair")
        codes, exponents = encode_source(torch.from_numpy(values), 8, args.block)
        grouped = codes.numpy().reshape(4, codes.shape[1], -1, args.block).astype(np.int16)
        previous = filter_menu(grouped, exponents.numpy())
        prepared, domain = prepared_sources(grouped, exponents.numpy(), forms)
        costs = np.stack([algorithm_cost(algorithm, prepared, domain, args.block)[0]
                          for algorithm in algorithms])
        best_index = np.argmin(costs, axis=0).astype(np.int8)
        all_five = costs.min(axis=0)
        baseline = previous["single_mix_augmented"]
        baseline_five = previous["five_only_augmented"]
        selected = np.minimum(baseline, all_five)
        selected_five = np.minimum(baseline_five, all_five)
        improved = selected < baseline
        panels = (source["output_channels"] + 127) // 128
        if panels < 1:
            raise ValueError("positive output-channel count required")
        filename = f"operator{index:03d}.npz"
        np.savez_compressed(
            args.output / filename, algorithm_costs=costs, catalogue_argmin=best_index,
            improved_over_previous=improved,
            previous_with_four=baseline.astype(np.int8), previous_five_only=baseline_five.astype(np.int8),
            selected_with_four=selected.astype(np.int8), selected_five_only=selected_five.astype(np.int8),
            form_maximums=np.stack([prepared[form]["maximum"] for form in forms]),
            form_anchors=np.stack([prepared[form]["anchor"] for form in forms]), common_domain=domain,
        )
        row = dict(
            index=index, source=source, source_shape=list(values.shape), panels=panels,
            row_groups=int(domain.size), common_domain=int(domain.sum()),
            weighted_previous=int(baseline.sum()) * panels,
            weighted_catalogue=int(selected.sum()) * panels,
            weighted_previous_five=int(baseline_five.sum()) * panels,
            weighted_catalogue_five=int(selected_five.sum()) * panels,
            improved_rows=int(improved.sum()), arrays=filename,
            arrays_sha256=digest(args.output / filename),
            algorithm_eligible=[int((cost < 100).sum()) for cost in costs],
            algorithm_selected=[int(((best_index == i) & improved).sum()) for i in range(len(algorithms))],
        )
        report["operators"].append(row)
        save_report(args.output / "report.json", report)
        print(json.dumps({key: value for key, value in row.items() if key not in (
            "source", "algorithm_eligible", "algorithm_selected",
        )}), flush=True)
    keys = ("weighted_previous", "weighted_catalogue", "weighted_previous_five",
            "weighted_catalogue_five", "improved_rows", "row_groups")
    report.update(status="complete", totals={key: sum(row[key] for row in report["operators"]) for key in keys})
    save_report(args.output / "report.json", report)
    print(json.dumps(dict(status="complete", operators=len(report["operators"]), totals=report["totals"])))


if __name__ == "__main__":
    main()
