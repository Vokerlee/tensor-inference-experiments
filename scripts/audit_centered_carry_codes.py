"""Independent histogram-window check; shared old F2/quantizer input preparation.

Does not import the new recoder or probe. No receiving products or neural forward
are performed, so exact code restoration is distinct from an executed receiver.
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
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode

ROOT = Path(__file__).resolve().parents[1]


def oracle(q, mode, price):
    hist = np.zeros((len(q), 511), np.int32)
    np.add.at(hist, (np.arange(len(q))[:, None], q + 255), 1)
    cumulative = np.pad(hist.cumsum(-1), ((0, 0), (1, 0)))
    inside = cumulative[:, 256:512] - cumulative[:, :256]
    all_degrees = q.shape[1] - inside
    center_grid = np.arange(-127, 129, dtype=np.int16)
    scores = all_degrees + price * (center_grid[None] != 0)
    baseline = all_degrees[:, 127]
    if mode == "exhaustive":
        pick = scores.argmin(-1)
    elif mode == "sign":
        pick = np.where(scores[:, 0] <= scores[:, 255], 0, 255)
    elif mode == "midrange":
        pick = (
            np.clip(
                np.floor((q.min(-1).astype(np.float64) + q.max(-1) + 1) / 2), -127, 128
            ).astype(int)
            + 127
        )
    else:
        raise ValueError("unsupported candidate family")
    rows = np.arange(len(q))
    centers = np.where(scores[rows, pick] < baseline, center_grid[pick], 0).astype(
        np.int16
    )
    shifted = q.astype(np.int64) - centers[:, None]
    low = ((shifted + 128) % 256) - 128
    high = (shifted - low) // 256
    np.testing.assert_array_equal(low + 256 * high + centers[:, None], q)
    degree = np.count_nonzero(high, axis=-1)
    score = degree + price * (centers != 0)
    return centers, degree, score, baseline, low


def stats(centers, degree, score, baseline, low, mask):
    return dict(
        rows=int(mask.sum()),
        original_entries=int(baseline[mask].sum()),
        centered_entries=int(degree[mask].sum()),
        offset_rows=int(np.count_nonzero(centers[mask])),
        changed_rows=int(np.count_nonzero(centers[mask])),
        zero_low_rows=int(np.sum(np.all(low[mask] == 0, axis=-1))),
        weighted_score=int(score[mask].sum()),
    )


def audit(path):
    source = json.loads(path.read_text())
    assert source["status"] == "complete"
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    work_path = ROOT / source["work_report"]
    assert digest(work_path) == source["work_report_sha256"]
    values = decisions = 0
    assert len(source["operators"]) == 48
    for index, (identity, data, _weight, _bias) in enumerate(
        operators(ROOT, work_path)
    ):
        recorded = source["operators"][index]
        assert all(recorded[k] == v for k, v in identity.items())
        arrays_path = ROOT / recorded["arrays"]
        assert digest(arrays_path) == recorded["arrays_sha256"]
        coefficients = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        keys = set()
        with np.load(arrays_path, allow_pickle=False) as arrays:
            for g, first in enumerate(range(0, coefficients.shape[-1], 256)):
                group = recorded["groups"][g]
                fine = encode(coefficients[:, :, first : first + 256], 9)
                assert array_identity(fine.codes) == group["source_codes"]
                assert array_identity(fine.steps) == group["source_steps"]
                q = fine.codes.reshape(-1, fine.codes.shape[-1])
                values += q.size
                fixed = np.count_nonzero((q < -128) | (q > 127), axis=-1)
                fixed = (fixed > 0) & (fixed <= 8)
                fixed_key = f"g{g}_fixed_s8"
                keys.add(fixed_key)
                np.testing.assert_array_equal(arrays[fixed_key], fixed)
                expected = [
                    f"{m}-p{p}"
                    for m in ("sign", "midrange", "exhaustive")
                    for p in (0, 1, 2, 4)
                ]
                assert [c["name"] for c in group["cases"]] == expected
                for case in group["cases"]:
                    mode, price = case["name"].split("-p")
                    price = int(price)
                    centers, degree, score, baseline, low = oracle(q, mode, price)
                    for field, value in (
                        ("centers", centers),
                        ("degree", degree),
                        ("score", score),
                    ):
                        key = f"g{g}_{case['name']}_{field}"
                        keys.add(key)
                        np.testing.assert_array_equal(arrays[key], value)
                    assert (
                        case["candidate_evaluations_per_row"]
                        == dict(sign=3, midrange=2, exhaustive=257)[mode]
                    )
                    assert (
                        stats(
                            centers, degree, score, baseline, low, np.ones(len(q), bool)
                        )
                        == case["all_fine"]
                    )
                    assert (
                        stats(centers, degree, score, baseline, low, fixed)
                        == case["fixed_s8"]
                    )
                    decisions += len(q)
            assert set(arrays.files) == keys
    return dict(
        source_values_checked=values, decisions_checked=decisions, operators_checked=48
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_centered_carry_codes.py",
            "frozen_spatial_inputs.py",
            "winograd_error_observer.py",
            "winograd_precision_control.py",
            "winograd_reference.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = audit(args.source)
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Independent histogram-window decisions/statistics; old frozen inputs, F2 graph and source encoder shared. No receiver product, changed-network quality, physical service or energy check."
            ],
        ),
    )


if __name__ == "__main__":
    main()
