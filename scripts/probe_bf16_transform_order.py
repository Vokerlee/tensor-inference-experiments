"""Offline F4 transform-association diagnostic on four old frozen operators.

This is not an activation precision controller or a complete-model study.
"""

from pathlib import Path
import argparse
import json
import torch
from array_evidence_audit import array_identity, digest
from experiment_evidence import source_provenance, save_report
from probe_bf16_winograd_controls import SOURCES as CONTROL_SOURCES
from bf16_winograd_receiver import prepare, replay, Prepared
from frozen_spatial_inputs import operators
from probe_spatial_digit_quality import error_record
from winograd_reference import transforms

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = ROOT
    torch.set_num_threads(2)
    provenance = source_provenance(
        root, tuple(dict.fromkeys((Path(__file__).name, *CONTROL_SOURCES)))
    )
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    assert digest(root / parent["work_report"]) == parent["work_report_sha256"]
    results = []
    for index, (identity, data, weight, bias) in enumerate(
        operators(root, root / parent["work_report"])
    ):
        if index not in (0, 5, 12, 23):
            continue
        base = prepare(weight, bias, method="f4")
        kernel = torch.from_numpy(weight)
        g = transforms(4, dtype=torch.float32).weight
        coefficients = {
            "left-first": base.coefficients,
            "right-first": (g @ (kernel @ g.t()))
            .permute(2, 3, 1, 0)
            .reshape(36, weight.shape[1], len(weight))
            .contiguous()
            .bfloat16(),
            "fp64-prepared": (g.double() @ kernel.double() @ g.double().t())
            .permute(2, 3, 1, 0)
            .reshape(36, weight.shape[1], len(weight))
            .contiguous()
            .bfloat16(),
        }
        cases = {}
        for mode, c in coefficients.items():
            prepared = Prepared(base.channels, base.outputs, c, base.bias, "f4")
            out = replay(data["patches"], prepared).output
            cases[mode] = dict(
                transformed_weight_bf16_values=c.numel(),
                changed_bf16_weight_words=int(
                    (c.view(torch.int16) != base.coefficients.view(torch.int16)).sum()
                ),
                output_identity=array_identity(out),
                vs_direct=error_record(out, data["reference_fp64"])[0],
                vs_historical=error_record(out, data["f4-bf16-output"])[0],
            )
        results.append(dict(**identity, cases=cases))
    out = args.output
    out.resolve().relative_to(root / "results")
    out.mkdir(parents=True, exist_ok=False)
    save_report(
        out / "report.json",
        dict(
            status="complete",
            **provenance,
            operators=results,
            limitations=[
                "Four representative frozen operators only; current CPU arithmetic, no target accumulation fidelity or task-quality claim.",
                "Different weight-transform association/precision is an offline numerical diagnostic, not activation calibration or a proposed dynamic precision controller.",
                "No output tensor, weight archive or new model is persisted.",
            ],
        ),
    )
    for r in results:
        print(
            r["layer"],
            {
                k: (
                    c["changed_bf16_weight_words"],
                    c["vs_direct"]["relative_l2"],
                    c["vs_historical"]["relative_l2"],
                )
                for k, c in r["cases"].items()
            },
        )


if __name__ == "__main__":
    main()
