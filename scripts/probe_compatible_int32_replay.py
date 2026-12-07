"""Replay every compatible integer mode with actual INT32 partial arrays.

Source-only certificates run before receiving products, once per K source group
and reused across output panels. All reconstructed integers and final FP32
outputs must match historical INT64 execution. Validation uses wide temporary
checks; this is not an optimized hardware or timing implementation.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_compatible_integer_modes import MODES, SOURCES, replay
from probe_spatial_digit_quality import error_record

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(
        ROOT,
        tuple(
            dict.fromkeys(
                (Path(__file__).name, "probe_compatible_integer_modes.py", *SOURCES)
            )
        ),
    )
    parent = json.loads(a.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        parent_report_sha256=digest(a.parent),
        operators=[],
        limitations=[
            "Same48 frozen convolution inputs, not complete decoder trajectories or final image quality.",
            "INT32 storage for required reconstructed partials; INT64 validation temporaries are instrumentation.",
            "Typed vector/receiver instructions, source buffering and physical memory transactions remain hardware proposals.",
            "Offline integer references verify outputs and are not part of a deployed width selector.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        outputs, groups, source = replay(
            data["patches"], weight, bias, accumulator_bits=32
        )
        assert source == old["source"] and len(groups) == len(old["groups"])
        for before, after in zip(old["groups"], groups, strict=True):
            assert {k: v for k, v in before.items() if k != "work"} == {
                k: v for k, v in after.items() if k != "work"
            }
            for mode in MODES:
                expected = dict(before["work"][mode])
                expected["accumulator_bits"] = 32
                assert after["work"][mode] == expected
        metrics, per_region = error_record(outputs["direct"], data["reference_fp64"])
        assert metrics == old["metrics"]
        for output in outputs.values():
            assert array_identity(output) == old["output_identity"]
        report["operators"].append(
            dict(
                **identity,
                source=source,
                groups=groups,
                metrics=metrics,
                output_identity=array_identity(outputs["direct"]),
                per_region_squared_error=per_region.tolist(),
                all_integer_group_and_three_fp32_modes_match_parent=True,
            )
        )
        save_report(a.output / "report.json", report)
        print("INT32_REPLAY", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
