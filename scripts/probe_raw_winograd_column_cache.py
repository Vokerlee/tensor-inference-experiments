"""Verify bounded column-cache codes against audited frozen frontend codes.

Golden full transforms are offline validation arrays, not deployed buffers.
Code/step equality hands off to previously checked products; products are not
rerun or represented as a new independent output-quality measurement.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from raw_winograd_column_cache import coordinate_rows, prepare_column
from raw_winograd_frontends import encode_source, transform


ROOT = Path(__file__).resolve().parents[1]


def stream_check(windows, coordinate, column, expected_codes, expected_steps):
    code_hash, step_hash = hashlib.sha256(), hashlib.sha256()
    count = 0
    for row in coordinate_rows(windows, coordinate, column):
        assert row.window == count
        np.testing.assert_array_equal(row.codes, expected_codes[count])
        assert row.step.view(np.uint32) == expected_steps[count].view(np.uint32)
        code_hash.update(row.codes.tobytes())
        step_hash.update(row.step.tobytes())
        assert row.transform_scratch_bytes == 8 * windows.shape[1]
        assert row.code_buffer_bytes == windows.shape[1]
        count += 1
    assert count == len(windows)
    codes = array_identity(expected_codes.astype(np.int8))
    steps = array_identity(expected_steps)
    assert codes["sha256"] == code_hash.hexdigest()
    assert steps["sha256"] == step_hash.hexdigest()
    m, k = windows.shape[:2]
    return dict(
        coordinate=coordinate,
        column=column,
        codes=codes,
        steps=steps,
        workspace_bytes=8 * k,
        code_bytes=m * k,
        scale_bytes=4 * m,
        retained_code_bytes=k,
        retained_scale_bytes=4,
        source_transform_scalar_additions=3 * m * k,
        source_values_read=4 * m * k,
        coordinate_abs_values=m * k,
        coordinate_maximum_comparisons=m * (k - 1),
        containing_scale_rows=m,
        scalar_encoding_divisions=m * k,
        scalar_control_bytes_not_priced=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preparation",
        choices=("column-cache", "coordinate-stream"),
        default="column-cache",
    )
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "raw_winograd_column_cache.py",
            "raw_winograd_frontends.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "winograd_precision_control.py",
            "winograd_input_encoding.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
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
        preparation=args.preparation,
        limitations=[
            "Original frozen inputs; code/scale replay is not a new output-quality experiment.",
            "The bounded arithmetic helper has caller-owned input and final code/scale buffers; offline golden arrays and validation checks are excluded from deployed work.",
            "Source packing, bank service, weight/result lifetimes and complete finite-memory scheduling are not established by this check.",
        ],
    )
    for identity, data, _, _ in operators(ROOT, work):
        old = source["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        mode = (
            "fp32-direct"
            if args.preparation == "coordinate-stream"
            else "fp32-horizontal"
        )
        golden = transform(data["patches"], mode).values
        front = next(f for f in old["frontends"] if f["key"] == mode)
        assert array_identity(golden) == front["source_transform_identity"]
        patches = data["patches"]
        # Offline arrangement of existing patch views; not an additional
        # physical input-buffer reservation for the streaming helper.
        windows = np.concatenate(
            [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
        )
        checks = []
        for g, start in enumerate(range(0, golden.shape[2], 256)):
            expected, _ = encode_source(golden[:, :, start : start + 256])
            group = front["groups"][g]
            assert array_identity(expected.codes) == group["source_codes"]
            assert array_identity(expected.steps) == group["source_steps"]
            expected_codes = expected.codes.reshape(4, 4, len(windows), -1)
            expected_steps = expected.steps.reshape(4, 4, len(windows))
            for column in range(4):
                if args.preparation == "coordinate-stream":
                    for i in range(4):
                        checks.append(
                            dict(
                                channel_start=start,
                                **stream_check(
                                    windows[:, start : start + 256],
                                    i,
                                    column,
                                    expected_codes[i, column],
                                    expected_steps[i, column],
                                ),
                            )
                        )
                    continue
                cache = prepare_column(windows[:, start : start + 256], column)
                np.testing.assert_array_equal(cache.codes, expected_codes[:, column])
                np.testing.assert_array_equal(
                    cache.steps.view(np.uint32),
                    expected_steps[:, column].view(np.uint32),
                )
                checks.append(
                    dict(
                        channel_start=start,
                        column=column,
                        codes=array_identity(cache.codes),
                        steps=array_identity(cache.steps),
                        workspace_bytes=cache.workspace_bytes,
                        **cache.counters,
                    )
                )
        report["operators"].append(dict(**identity, columns=checks))
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: all column codes/scales match",
            flush=True,
        )
    rows = [c for o in report["operators"] for c in o["columns"]]
    assert len(report["operators"]) == len(source["operators"]) == 48
    report.update(
        status="complete",
        columns=len(rows),
        source_code_values_checked=sum(c["code_bytes"] for c in rows),
        maximum_vector_workspace_bytes=max(c["workspace_bytes"] for c in rows),
        maximum_column_cache_bytes=max(
            c.get("retained_code_bytes", c["code_bytes"])
            + c.get("retained_scale_bytes", c["scale_bytes"])
            for c in rows
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
