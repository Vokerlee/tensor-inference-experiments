"""Check six-plane online retirement against all frozen raw post8 outputs.

Panels coexist only in this offline oracle; a deployed N-outer schedule needs
one panel. Products and scales use the established numerical executor. The new
retirement graph is separately checked against its independent old inverse.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from raw_winograd_frontends import transform
from raw_winograd_receiver import evaluate
from winograd_column_scatter import assemble_tiles
from winograd_online_scatter import OnlineColumnScatter
from winograd_precision_control import coefficients


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_online_scatter.py",
            "raw_winograd_frontends.py",
            "raw_winograd_receiver.py",
            "winograd_column_scatter.py",
            "winograd_precision_control.py",
            "winograd_input_encoding.py",
            "winograd_reference.py",
            "winograd_error_observer.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    work = ROOT / source["work_report"]
    assert digest(work) == source["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Same frozen inputs and shared product/scale executor; this verifies retirement arithmetic, not new neural quality.",
            "A deployed N-outer plan retains one six-plane panel plus one retired vector; all panels coexist here only as offline output validation.",
            "Output-vector RMW bandwidth, banks, DMA overlap and complete general-memory residency are not proved or priced.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = source["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        values = transform(data["patches"], "fp32-horizontal").values
        _, weights = coefficients(data["patches"], weight)
        front = next(f for f in old["frontends"] if f["key"] == "fp32-horizontal")
        assert array_identity(values) == front["source_transform_identity"]
        collectors = [
            OnlineColumnScatter(
                groups=len(front["groups"]),
                windows=values.shape[1],
                outputs=min(128, weight.shape[0] - n),
            )
            for n in range(0, weight.shape[0], 128)
        ]

        def retire(k, products):
            assert not products.flags.writeable
            planes = products.reshape(4, 4, *products.shape[1:])
            for j in range(4):
                for i in range(4):
                    for m in range(values.shape[1]):
                        for panel, collector in enumerate(collectors):
                            n = panel * 128
                            collector.push(
                                k, j, i, m, planes[i, j, m, n : n + collector.outputs]
                            )

        baseline, groups, receiver = evaluate(values, weights, bias, retire=retire)
        assert groups == front["groups"]
        windows = np.concatenate([c.finish() for c in collectors], axis=1)
        result = assemble_tiles(windows)
        if bias is not None:
            result += bias[None, :, None, None]
        case = next(c for c in old["cases"] if c["key"] == "fp32-horizontal/scatter")
        assert (
            array_identity(result)
            == array_identity(baseline["scatter"])
            == case["output_identity"]
        )
        additions = sum(c.scalar_additions for c in collectors)
        assert additions == receiver["early_inverse_logical_scalar_additions"]
        report["operators"].append(
            dict(
                **identity,
                output_identity=array_identity(result),
                output_values_checked=result.size,
                vector_retirements=sum(c.calls for c in collectors),
                scalar_additions=additions,
                per_panel_retained_bytes=[c.retained_bytes for c in collectors],
                maximum_retired_vector_bytes=max(c.outputs * 4 for c in collectors),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: online output words and add counts PASS",
            flush=True,
        )
    assert len(report["operators"]) == len(source["operators"]) == 48
    report.update(
        status="complete",
        output_values_checked=sum(
            o["output_values_checked"] for o in report["operators"]
        ),
        vector_retirements=sum(o["vector_retirements"] for o in report["operators"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
