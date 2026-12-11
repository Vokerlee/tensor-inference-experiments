"""Static complete-operator applicability test before a new activation campaign.

The spectra and condition numbers are floating-point diagnostics. No finite
spectral enclosure, runtime policy, hardware energy or final-quality result
is established. Only selected remote parameter intervals are downloaded.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import geometry, reconstruct_w8


ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).with_name("full_operator_cases.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "bounded_remote_parameters.py", "full_operator_geometry.py",
        "full_operator_cases.json", "experiment_evidence.py", "array_evidence_audit.py",
    ))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    selection = json.loads(SELECTION.read_text())
    inputs = download_cases(selection, args.transient_cache)
    report = dict(
        status="running", scope=__doc__, **provenance, inputs=inputs, cases=[],
        selection_sha256=sha256(SELECTION.read_bytes()).hexdigest(),
        limitations=[
            "Eight prespecified operators from two pinned families; not all model layers",
            "Original checkpoint dtype versus complete-domain shared-K256 POT W8",
            "Complete-domain W8 scales can differ from earlier independently prepared N128 receivers",
            "Centered operator is a geometry control, not a claim about a following LayerNorm",
            "Joint GLU expansion includes both branches before nonlinear gating",
            "Affine biases are recorded but excluded from homogeneous condition/angle limits",
            "Approximate FP64 eigenvalues are not outward-rounded spectral guarantees",
            "No activation draws, native arithmetic, full model evaluation or target energy measurement",
            "Transient payloads exist only on the hosted runner; no model artifact or cache is published",
        ],
    )
    save_report(args.output / "report.json", report)
    for case, receipt in zip(selection["cases"], inputs["cases"], strict=True):
        raw = cached_tensor(args.transient_cache, case, receipt, "weight")
        weight = raw.reshape(raw.shape[0], -1)
        bias = (cached_tensor(args.transient_cache, case, receipt, "bias")
                if case["bias"] else np.zeros(weight.shape[0]))
        record = dict(index=case["index"], family=case["family"], role=case["role"],
                      weight_key=case["weight_key"], source=case["source"],
                      bias_norm=float(np.linalg.norm(bias)),
                      homogeneous_limits_apply_to_linear_component_only=bool(np.any(bias)),
                      first_n128_rank_cap=min(128, weight.shape[0], weight.shape[1]),
                      k256_groups=(weight.shape[1] + 255) // 256,
                      n128_panels=(weight.shape[0] + 127) // 128, variants={})
        arrays = {}
        for variant in ("checkpoint", "pot_w8"):
            selected, exponents = (weight, None) if variant == "checkpoint" else reconstruct_w8(weight)
            metrics, spectra = geometry(selected)
            metrics["weight_pot_exponents"] = exponents
            metrics["weight_relative_reconstruction_error"] = float(
                np.linalg.norm(selected - weight) / np.linalg.norm(weight)
            )
            record["variants"][variant] = metrics
            arrays.update({variant + "_" + name: values for name, values in spectra.items()})
        filename = f"case{case['index']:02d}.npz"
        np.savez_compressed(args.output / filename, **arrays)
        record.update(statistics=filename, statistics_sha256=sha256(
            (args.output / filename).read_bytes()).hexdigest())
        report["cases"].append(record)
        save_report(args.output / "report.json", report)
        print(json.dumps({"case": case["index"], "role": case["role"],
                          "shape": list(weight.shape), "w8": record["variants"]["pot_w8"]}), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)
    print("Complete static full-operator diagnostic: 8 cases, 16 variants, 32 spectra", flush=True)


if __name__ == "__main__":
    main()
