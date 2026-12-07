"""Independent integer-loop audit of retained cross-domain work counts.

Does not import candidate split/transform/count/execution routines. Existing
producer reconstruction is anchored to historical source hashes; literal F2
matrices and integer OR/shift loops independently check every reported action.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_exact_winograd import reconcile_k
from producer_grid import quantize

ROOT = Path(__file__).resolve().parents[1]
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
INFLUENCE = np.outer([1, 2, 2, 1], [1, 2, 2, 1])


def count(values, *, limit, normalize):
    transformed = B @ values.astype(np.int64) @ B.T
    rows = transformed.transpose(2, 3, 0, 1).reshape(-1, values.shape[1])
    low_vectors = dense = sparse = nonunit = adds = merges = 0
    histogram = [0] * 257
    shift_histogram = {}
    for vector in rows:
        shift = 0
        if normalize:
            bits = int(np.bitwise_or.reduce(np.abs(vector)))
            shift = (bits & -bits).bit_length() - 1 if bits else 0
            vector = vector >> shift
            shift_histogram[str(shift)] = shift_histogram.get(str(shift), 0) + 1
        low = ((vector + 128) & 255) - 128
        high = (vector - low) // 256
        degree = int(np.count_nonzero(high))
        histogram[degree] += 1
        low_vectors += int(np.any(low))
        merges += int(degree > 0)
        if degree > limit:
            dense += 1
        elif degree:
            sparse += degree
            adds += degree - 1
            nonunit += int(np.count_nonzero(np.abs(high) > 1))
    return dict(
        low_array_vectors=low_vectors,
        high_array_vectors=dense,
        sparse_weight_row_uses=sparse,
        sparse_nonsign_coefficient_vectors=nonunit,
        sparse_accumulation_vector_adds=adds,
        high_merge_vectors=merges,
        high_degree_histogram=histogram,
    ), shift_histogram


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "frozen_spatial_inputs.py",
            "producer_grid.py",
            "producer_exact_winograd.py",
            "producer_grid_winograd.py",
            "winograd_input_encoding.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    screen = json.loads(a.screen.read_text())
    parent = json.loads(a.parent.read_text())
    assert screen["status"] == parent["status"] == "complete" and screen[
        "parent_report_sha256"
    ] == digest(a.parent)
    work = ROOT / parent["work_report"]
    assert digest(work) == screen["work_report_sha256"]
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        screen_sha256=digest(a.screen),
        operators=0,
        source_groups=0,
        checked_controls=0,
        checked_transformed_rows=0,
        spatial_controls=0,
    )
    for identity, data, weight, _ in operators(ROOT, work):
        old = screen["operators"][report["operators"]]
        assert all(old[k] == v for k, v in identity.items())
        grid = quantize(torch.from_numpy(data["patches"]), spatial=1, group=128, bits=8)
        aligned = reconcile_k(
            grid.windows(0, 4 * len(data["patches"]), tile=2, padding=0)
        )
        codes = aligned.codes.numpy()[:, : weight.shape[1]]
        for g in old["source_groups"]:
            x = codes[:, g["channel_start"] : g["channel_start"] + g["channels"]]
            assert array_identity(x) == g["source_codes"]
            controls = [(x, c["work"], c) for c in g["frontier"]["baseline"]]
            for c in g["frontier"]["hybrid"]:
                base = 1 << c["bits"]
                low = ((x + base // 2) & (base - 1)) - base // 2
                high = (x - low) // base
                controls.append((low, c["main"], c))
                s = c["spatial"]
                degree = int(np.sum((high != 0) * INFLUENCE))
                nonunit = int(np.sum((np.abs(high) > 1) * INFLUENCE))
                assert (
                    s["sparse_weight_row_uses"]
                    == s["residual_accumulation_vector_adds"]
                    == degree
                )
                assert s["sparse_coefficient_vector_multiplies"] == nonunit
                assert s["source_high_values"] == np.count_nonzero(high)
                report["spatial_controls"] += 1
            for values, expected, c in controls:
                actual, shifts = count(
                    values, limit=c["limit"], normalize=c["normalize"]
                )
                assert all(expected[k] == v for k, v in actual.items())
                if c["normalize"]:
                    assert expected["normalization"]["common_shift_histogram"] == shifts
                report["checked_controls"] += 1
                report["checked_transformed_rows"] += 16 * len(x)
            report["source_groups"] += 1
        report["operators"] += 1
        print("CROSS_DOMAIN_AUDIT", report["operators"], flush=True)
    assert report["operators"] == 48
    report["status"] = "complete"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(a.output, report)


if __name__ == "__main__":
    main()
