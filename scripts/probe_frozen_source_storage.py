"""Check whether raw BF16 is a lossless storage control for frozen FP32 inputs.

Read capture arrays directly without loading weights or importing a model.
Byte counts describe the saved patches, not unique full-image pixels or traffic.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def storage_record(values):
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.ndim != 4
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite nonempty FP32 N,C,H,W patches required")
    words = values.view(np.uint32)
    low = words & np.uint32(65535)
    changed = int(np.count_nonzero(low))
    n, c, h, w = values.shape
    # Channel tails are padded only for counting producer128-cell eligibility.
    cells = np.pad(low.transpose(0, 2, 3, 1), ((0, 0), (0, 0), (0, 0), (0, (-c) % 128)))
    cells = cells.reshape(-1, 128)
    exact_cells = int(np.count_nonzero(~np.any(cells, axis=1)))
    return dict(
        shape=list(values.shape),
        values=int(values.size),
        fp32_logical_bytes=int(values.nbytes),
        non_bf16_exact_values=changed,
        bf16_bit_exact=changed == 0,
        lossless_bf16_logical_bytes=int(2 * values.size) if changed == 0 else None,
        producer128_cells=len(cells),
        bf16_exact_producer128_cells=exact_cells,
        nonexact_fraction=changed / values.size,
        exponent_field_histogram={
            str(int(k)): int(v)
            for k, v in zip(*np.unique((words >> 23) & 255, return_counts=True))
        },
        negative_zero_values=int(np.count_nonzero(words == np.uint32(0x80000000))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    work = json.loads(args.work.read_text())
    assert work["status"] == "complete"
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        work_report=str(args.work.resolve().relative_to(ROOT)),
        work_report_sha256=digest(args.work),
        operators=[],
        limitations=[
            "Saved overlapping patches are not unique full-image pixels or actual memory transactions.",
            "Bit-exact BF16 eligibility is a storage check, not an approximate BF16 quality evaluation.",
            "Producer-cell eligibility does not implement a mixed-format codec; headers/routing/alignment need separate costs.",
            "No weights/model are loaded and no new activations or inference outputs are generated.",
        ]
    )
    for capture, parent in enumerate(work["captures"]):
        cp = ROOT / parent["report"]
        assert digest(cp) == parent["sha256"]
        contents = json.loads(cp.read_text())
        for item in [o for o in work["operators"] if o["capture"] == capture]:
            original = next(
                o for o in contents["operators"] if o["layer"] == item["layer"]
            )
            path = cp.parent / original["arrays"]
            assert (
                digest(path)
                == original["arrays_sha256"]
                == item["source_arrays_sha256"]
            )
            with np.load(path, allow_pickle=False) as arrays:
                stats = storage_record(arrays["patches"])
            assert stats["shape"] == original["patch_shape"]
            report["operators"].append(
                dict(
                    capture=capture,
                    layer=item["layer"],
                    source_arrays=str(path.relative_to(ROOT)),
                    source_arrays_sha256=original["arrays_sha256"],
                    statistics=stats,
                )
            )
    assert len(report["operators"]) == 48
    totals = {
        key: sum(o["statistics"][key] for o in report["operators"])
        for key in (
            "values",
            "fp32_logical_bytes",
            "non_bf16_exact_values",
            "producer128_cells",
            "bf16_exact_producer128_cells",
        )
    }
    totals["all_inputs_bit_exact_bf16"] = totals["non_bf16_exact_values"] == 0
    totals["whole_bf16_logical_bytes_if_exact"] = (
        2 * totals["values"] if totals["all_inputs_bit_exact_bf16"] else None
    )
    report.update(
        status="complete",
        totals=totals,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
