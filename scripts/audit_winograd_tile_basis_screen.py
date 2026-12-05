"""Independent matrix-form audit of saved Winograd/tile-mask opportunities.

Rebuilds adjacent input windows and source/output spectra without importing
the screen. FP64 output spectra are compared with explicit tolerance, not
claimed bitwise equal across different reduction orders.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
ORIGINS = [(0, 0), (0, 2), (2, 0), (2, 2)]


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=8e-15, atol=1e-24)


def check_operator(record, saved, source, reference, budgets):
    count, channels = source.shape[:2]
    transformed = np.stack(
        [
            (B @ source[..., y : y + 4, x : x + 4] @ B.T)
            .reshape(count, channels, 16)
            .transpose(0, 2, 1)
            for y, x in ORIGINS
        ],
        axis=1,
    )
    basis = np.einsum("ab,rbpc->rapc", H, transformed)
    source_energy = np.square(basis).sum((2, 3))
    close(saved["row_energy"], source_energy)
    tail = (-channels) % 256

    def active(v):
        padded = np.pad(v, ((0, 0), (0, 0), (0, 0), (0, tail)))
        return np.any(padded.reshape(count, 4, 16, -1, 256) != 0, axis=-1)

    activity, direct = active(basis), active(transformed)
    np.testing.assert_array_equal(saved["active_k_groups"], activity)
    np.testing.assert_array_equal(saved["direct_active_k_groups"], direct)
    masks = np.array(
        [[False, *[bool(mode & 2**k) for k in range(3)]] for mode in range(8)]
    )
    np.testing.assert_array_equal(saved["masks"], masks)
    domains = [("source", source_energy)]
    if "output_row_energy" in saved:
        tiles = np.stack(
            [
                reference[..., y : y + 2, x : x + 2]
                .reshape(count, reference.shape[1], 4)
                .transpose(0, 2, 1)
                for y, x in ORIGINS
            ],
            axis=1,
        )
        output = np.square(np.einsum("ab,rbpc->rapc", H, tiles)).sum((2, 3))
        close(saved["output_row_energy"], output)
        domains.append(("output_oracle", output))
    expected_cases = [(name, exponent) for name, _ in domains for exponent in budgets]
    assert [
        (row.get("decision_domain", "source"), row["tolerance_bits"])
        for row in record["rows"]
    ] == expected_cases
    assert saved["selected_mask"].shape == (count, len(expected_cases))
    savings = activity.sum((2, 3)) @ masks.T.astype(int)
    for column, ((domain, exponent), row) in enumerate(
        zip(expected_cases, record["rows"], strict=True)
    ):
        domain_energy = dict(domains)[domain]
        errors = domain_energy @ masks.T
        ceiling = np.ldexp(domain_energy.sum(1), -exponent)
        modes = []
        for region in range(count):
            feasible = [
                mode for mode in range(8) if errors[region, mode] <= ceiling[region]
            ]
            modes.append(
                min(
                    feasible,
                    key=lambda mode: (
                        -int(savings[region, mode]),
                        -int(masks[mode].sum()),
                        errors[region, mode],
                        mode,
                    ),
                )
            )
        np.testing.assert_array_equal(saved["selected_mask"][:, column], modes)
        dropped = masks[modes]
        retained = 4 - dropped.sum(1)
        expected = dict(
            regions=count,
            source_energy=float(source_energy.sum()),
            squared_source_error=float((source_energy * dropped).sum()),
            baseline_nonzero_k256_vectors=int(direct.sum()),
            basis_nonzero_k256_vectors_before_omission=int(activity.sum()),
            basis_nonzero_k256_vectors_after_omission=int(
                (activity * ~dropped[:, :, None, None]).sum()
            ),
            retained_tile_rows_histogram=np.bincount(retained, minlength=5).tolist(),
            input_haar_scalar_additions=128 * count * channels,
            baseline_inverse_n128_vector_additions=96 * count,
            inverse_after_shared_mask_n128_vector_additions=int(
                24 * retained.sum() + 32 * count
            ),
            dense_unpruned_inverse_before_haar_n128_vector_additions=224 * count,
        )
        if len(domains) == 2:
            expected.update(
                receiver_energy=float(output.sum()),
                squared_receiver_error=float((output * dropped).sum()),
            )
        for key, value in expected.items():
            if isinstance(value, float):
                close(row[key], value)
            else:
                assert row[key] == value, key
    return len(expected_cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    report = json.loads(args.candidate.read_text())
    assert report["status"] == "complete"
    captures = []
    for parent in report["captures"]:
        path = ROOT / parent["report"]
        assert digest(path) == parent["sha256"]
        captures.append((path.parent, json.loads(path.read_text())))
    expected = [
        (index, row["layer"])
        for index, (_, capture) in enumerate(captures)
        for row in capture["operators"]
    ]
    assert [(row["capture"], row["layer"]) for row in report["operators"]] == expected
    checked = []
    counters = [0] * len(captures)
    for row in report["operators"]:
        index = row["capture"]
        directory, capture = captures[index]
        original = capture["operators"][counters[index]]
        counters[index] += 1
        path = directory / original["arrays"]
        assert digest(path) == original["arrays_sha256"] == row["source_sha256"]
        target = ROOT / row["arrays"]
        assert digest(target) == row["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data, np.load(
            target, allow_pickle=False
        ) as saved:
            budgets = report.get(
                "tolerance_bits", [r["tolerance_bits"] for r in row["rows"]]
            )
            cases = check_operator(
                row,
                saved,
                data["patches"].astype(np.float64),
                data["reference_fp64"],
                budgets,
            )
        checked.append(dict(capture=index, layer=row["layer"], cases=cases))
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            candidate=dict(
                report=str(args.candidate.resolve().relative_to(ROOT)),
                sha256=digest(args.candidate),
            ),
            checked=checked,
            cases=sum(row["cases"] for row in checked)
        ),
    )
    print(
        "Independent operator/case checks:",
        len(checked),
        sum(row["cases"] for row in checked),
        flush=True,
    )


if __name__ == "__main__":
    main()
