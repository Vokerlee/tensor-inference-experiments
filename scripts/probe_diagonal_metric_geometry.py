"""Can inexpensive prepared metrics repair full-operator conditioning?

Same six structurally injective complete W8 operators as the earlier static
control. Numerical conditioning is compared with exact dyadic variational
witnesses. No activation campaign, changed GEMM weights or native claim.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np

from bounded_remote_parameters import cached_tensor, download_cases
from diagonal_metric_geometry import profile
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8


ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).with_name("full_operator_cases.json")
SELECTED = (0, 2, 3, 4, 5, 6)
PRIOR = ROOT / "reports/statistics/2026-12-11-full-operator-geometry"


def prior_report():
    manifest = json.loads((PRIOR / "manifest.json").read_text())
    data = (PRIOR / "evidence.zip").read_bytes()
    if sha256(data).hexdigest() != manifest["capsule_sha256"]:
        raise ValueError("Earlier complete-operator capsule changed")
    with zipfile.ZipFile(PRIOR / "evidence.zip") as archive:
        raw = archive.read("report.json")
    if sha256(raw).hexdigest() != manifest["report_sha256"]:
        raise ValueError("Earlier complete-operator report changed")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, "diagonal_metric_geometry.py", "diagonal_metric_certificate.py",
        "full_operator_geometry.py", "bounded_remote_parameters.py", "full_operator_cases.json",
        "experiment_evidence.py", "array_evidence_audit.py",
    ))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    old = prior_report()
    selection = json.loads(SELECTION.read_text())
    selection["cases"] = [dict(c, bias=None, bias_key=None) for c in selection["cases"]
                          if c["index"] in SELECTED]
    assert tuple(c["index"] for c in selection["cases"]) == SELECTED
    inputs = download_cases(selection, args.transient_cache)
    report = dict(
        status="running", scope=__doc__, **provenance, inputs=inputs, cases=[],
        selected_indices=SELECTED, selection_sha256=sha256(SELECTION.read_bytes()).hexdigest(),
        prior_capsule_sha256=sha256((PRIOR / "evidence.zip").read_bytes()).hexdigest(),
        prior_report_sha256=json.loads((PRIOR / "manifest.json").read_text())["report_sha256"],
        limitations=[
            "Same coherent complete-domain K256 POTW8 operators, not changed trained weights",
            "Raw linear component only; affine, nonlinear, normalization epsilon and native contracts separate",
            "Numerical Gram eigenvalues and inverse residuals are diagnostic, not spectral certificates",
            "Exact exclusions concern condition-number targets for every positive diagonal metric",
            "A quantizer-constrained or probabilistic policy may work despite poor uniform conditioning",
            "Weighted-source error ratios change with the metric, so condition improvement is not an admission gain",
            "Metadata counts use FP64 research coefficients; they are footprints, not per-row traffic",
            "Group control uses three coefficient products after each group's unweighted sums",
            "Coordinate control reuses d*x and d*q, adding two coefficient products per component",
            "Operation counts are explicit algebraic schedules, not chip timing or minimal energy",
            "No activation draws, native execution or final task quality was evaluated",
        ],
    )
    save_report(args.output / "report.json", report)
    for case, receipt in zip(selection["cases"], inputs["cases"], strict=True):
        index = case["index"]
        old_case = old["cases"][index]
        old_receipt = old["inputs"]["cases"][index]
        assert receipt["tensors"]["weight"]["sha256"] == old_receipt["tensors"]["weight"]["sha256"]
        raw = cached_tensor(args.transient_cache, case, receipt, "weight")
        weight, exponents = reconstruct_w8(raw.reshape(raw.shape[0], -1))
        metrics, arrays = profile(weight, exponents)
        previous = old_case["variants"]["pot_w8"]
        assert exponents == previous["weight_pot_exponents"]
        for field in ("source_lambda_min", "source_lambda_max"):
            old_field = "lambda_max" if field == "source_lambda_max" else field
            assert np.isclose(metrics["plain"][field], previous["linear"][old_field],
                              rtol=5e-5 if field == "source_lambda_min" else 1e-10, atol=1e-11)
        filename = f"case{index:02d}.npz"
        np.savez_compressed(args.output / filename, **arrays)
        result = dict(
            index=index, family=case["family"], role=case["role"], weight_key=case["weight_key"],
            shape=list(weight.shape), weight_pot_exponents=exponents,
            reconstructed_weight_sha256=sha256(weight.astype("<f8").tobytes()).hexdigest(),
            **metrics, statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(),
        )
        report["cases"].append(result)
        save_report(args.output / "report.json", report)
        print(json.dumps({"case": index, "conditions": {name: metrics[name]["condition"]
                          for name in ("plain", "group256", "coordinate")},
                          "exact_lower": metrics["exact_certificate"]["condition_lower_display"],
                          "excluded": metrics["exact_certificate"]["exactly_excluded_condition_targets"]}), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)
    print("Complete metric comparison: 6 operators, 18 spectra, 6 exact witnesses", flush=True)


if __name__ == "__main__":
    main()
