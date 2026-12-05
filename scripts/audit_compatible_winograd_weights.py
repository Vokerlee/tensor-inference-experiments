"""Independent exact-floor, operator and optimum audit of cached filter samples.

Does not import the rounding implementation or its numerical screen. Shared
helpers only load/hash previously captured inputs and record source provenance.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators


ROOT = Path(__file__).resolve().parents[1]
G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], np.int64)
Z = np.array([-1, 1, 1, -1])
SIGN = Z[:, None] * Z[None, :]
B_ROWS = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
A_ROWS = ((1, 1, 1, 0), (0, 1, -1, -1))


def spatial(u):
    result = np.empty((*u.shape[:-2], 3, 3), dtype=u.dtype)
    result[..., 0, 0], result[..., 0, 2] = u[..., 0, 0], u[..., 0, 3]
    result[..., 2, 0], result[..., 2, 2] = u[..., 3, 0], u[..., 3, 3]
    result[..., 0, 1] = u[..., 0, 1] - u[..., 0, 2]
    result[..., 1, 0] = u[..., 1, 0] - u[..., 2, 0]
    result[..., 1, 2] = u[..., 1, 3] - u[..., 2, 3]
    result[..., 2, 1] = u[..., 3, 1] - u[..., 3, 2]
    result[..., 1, 1] = u[..., 1, 1] - u[..., 1, 2] - u[..., 2, 1] + u[..., 2, 2]
    return result


def exact_floors(weight, step):
    ratios = [float(x).as_integer_ratio() for x in weight.ravel()]
    denominator = max(pair[1] for pair in ratios)
    numerators = [n * (denominator // d) for n, d in ratios]
    # Python integers avoid any assumption about the FP32 exponent spread.
    kernel = np.array(numerators, dtype=object).reshape(3, 3)
    numerator = G2.astype(object) @ kernel @ G2.T.astype(object)
    p, q = float(step).as_integer_ratio()
    floor = np.empty((4, 4), np.int64)
    integral = np.empty((4, 4), bool)
    for i, j in product(range(4), repeat=2):
        value = Fraction(
            int(numerator[i, j]) * q * int(SIGN[i, j]), 4 * denominator * p
        )
        assert abs(value) <= 127
        floor[i, j] = value.numerator // value.denominator
        integral[i, j] = value.denominator == 1
    return floor, integral


@lru_cache(maxsize=None)
def feasible_masks(margins):
    row_sums, column_sums = margins[:4], margins[4:]
    masks = []
    choices = [tuple(combinations(range(4), int(n))) for n in row_sums]
    for rows in product(*choices):
        counts = tuple(sum(j in row for row in rows) for j in range(4))
        if counts == column_sums:
            masks.append([[int(j in row) for j in range(4)] for row in rows])
    assert masks
    return np.array(masks, np.int64)


def check_controlled(weights, steps, codes):
    assert np.abs(codes.astype(np.int64)).max() <= 127
    assert not np.any(codes.astype(np.int64) @ Z)
    assert not np.any(Z @ codes.astype(np.int64))
    histogram = Counter()
    for weight, step, u in zip(weights, steps, codes):
        floor, integral = exact_floors(weight, step)
        margin = tuple(-np.r_[floor.sum(1), floor.sum(0)])
        candidates = feasible_masks(margin)
        candidates = candidates[
            ~np.any(candidates.astype(bool) & integral, axis=(1, 2))
        ]
        histogram[len(candidates)] += 1
        mask = u.astype(np.int64) * SIGN - floor
        assert np.any(np.all(mask == candidates, axis=(1, 2)))
        q = spatial((floor[None] + candidates) * SIGN)
        target = weight.astype(np.float64) / float(step)
        costs = np.sum((q - target) ** 2, axis=(1, 2))
        chosen = float(np.sum((spatial(u.astype(np.int64)) - target) ** 2))
        assert chosen == float(costs.min()), (chosen, costs.min())
    return {str(k): int(v) for k, v in sorted(histogram.items())}


def scale_steps(maxima, limit):
    ideal = np.where(maxima > 0, maxima / limit, 1)
    result = ideal.astype(np.float32)
    below = result.astype(np.float64) < ideal
    result[below] = np.nextafter(result[below], np.float32(np.inf))
    assert np.all(result.astype(np.float64) * limit >= maxima)
    return result


def full_group_scales(weights):
    o, c = weights.shape[:2]
    p = np.zeros((o, (c + 255) // 256), np.float64)
    t = np.zeros((*p.shape, 4, 4), np.float64)
    for group, start in enumerate(range(0, c, 256)):
        for output in range(o):
            w = weights[output, start : start + 256].astype(np.float64)
            p[output, group] = np.abs(w).max()
            t[output, group] = np.abs(G2 @ w @ G2.T).max(0) / 4
    return dict(
        spatial8=scale_steps(p, 127),
        spatial14=scale_steps(p, 14),
        common8=scale_steps(t.max((2, 3)), 127),
        coordinate8=scale_steps(t, 127),
    )


def metrics(weights, codes, steps):
    u = codes.astype(np.float64) * steps
    q = spatial(u)
    reference = np.zeros((len(weights), 2, 2, 4, 4), np.float64)
    actual = np.zeros_like(reference)
    recovered = np.zeros_like(reference)
    # Explicit signed coefficient loop; no shared transform/einsum collector.
    for p, r, s, t in product(range(2), range(2), range(4), range(4)):
        if 0 <= s - p < 3 and 0 <= t - r < 3:
            reference[:, p, r, s, t] = weights[:, s - p, t - r]
            recovered[:, p, r, s, t] = q[:, s - p, t - r]
        for i, j in product(range(4), repeat=2):
            factor = A_ROWS[p][i] * A_ROWS[r][j] * B_ROWS[i][s] * B_ROWS[j][t]
            if factor:
                actual[:, p, r, s, t] += factor * u[:, i, j]
    error, mismatch = actual - reference, actual - recovered
    return dict(
        sum_squared_error=float(np.sum(error**2)),
        reference_squared_energy=float(np.sum(reference**2)),
        operator_relative_l2=float(np.linalg.norm(error) / np.linalg.norm(reference)),
        recovered_kernel_mismatch_sse=float(np.sum(mismatch**2)),
        recovered_kernel_mismatch_maximum=float(np.max(np.abs(mismatch))),
        incompatible_filters=int(np.any(mismatch != 0, axis=(1, 2, 3, 4)).sum()),
        maximum_transformed_code=int(np.max(np.abs(codes))),
        transformed_code_histogram={
            str(int(k)): int(v) for k, v in zip(*np.unique(codes, return_counts=True))
        },
        output_coefficients=int(actual.size),
    )


def pooled_metrics(rows):
    """Use the recorded CPython 3.12 compensated-sum aggregation contract.

    Repeated += can differ in the last bit even when all per-layer metrics are
    identical. Integer counts still use exact integer addition.
    """
    result = {
        field: sum(row[field] for row in rows)
        for field in (
            "sum_squared_error",
            "reference_squared_energy",
            "recovered_kernel_mismatch_sse",
            "incompatible_filters",
        )
    }
    result["operator_relative_l2"] = float(
        np.sqrt(result["sum_squared_error"] / result["reference_squared_energy"])
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "frozen_spatial_inputs.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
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
            "Same cached weight sample, not activation/task or target hardware results.",
            "Does not import rounding/screen implementations; shared capture reader and evidence helpers are explicit.",
        ],
    )
    rng = np.random.default_rng(parent["sampling"]["seed"])
    totals = {}
    for identity, _, weights, _ in operators(ROOT, work):
        if identity["capture"] != 0:
            break
        row = parent["operators"][len(report["operators"])]
        assert all(row[k] == v for k, v in identity.items())
        assert row["weight_shape"] == list(weights.shape)
        path = ROOT / row["arrays"]
        assert digest(path) == row["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            chosen = np.sort(
                rng.choice(
                    weights.shape[0] * weights.shape[1],
                    min(
                        parent["sampling"]["maximum_filters_per_layer"],
                        weights.shape[0] * weights.shape[1],
                    ),
                    replace=False,
                )
            )
            o, c = np.unravel_index(chosen, weights.shape[:2])
            np.testing.assert_array_equal(o, arrays["output_indices"])
            np.testing.assert_array_equal(c, arrays["channel_indices"])
            assert row["sampled_filters"] == len(chosen)
            values = weights[o, c].copy()
            all_scales = full_group_scales(weights)
            for key, scales in all_scales.items():
                assert (
                    array_identity(scales)
                    == row["complete_group_scale_identities"][key]
                )
                np.testing.assert_array_equal(scales[o, c // 256], arrays[key])
            expected = {}
            for case in row["cases"]:
                key = case["key"]
                codes = arrays[key + "_codes"]
                steps = arrays[key + "_steps"]
                assert case["code_identity"] == array_identity(codes)
                if key == "compatible8":
                    np.testing.assert_array_equal(
                        steps, arrays["common8"][:, None, None]
                    )
                    histogram = check_controlled(values, steps[:, 0, 0], codes)
                    assert (
                        histogram
                        == case["preparation"]["admissible_candidates_histogram"]
                    )
                else:
                    base = key.removesuffix("-independent")
                    step = arrays[base]
                    if step.ndim == 1:
                        step = step[:, None, None]
                    if base.startswith("spatial"):
                        code = np.rint(values.astype(np.float64) / step).astype(
                            np.int64
                        )
                        np.testing.assert_array_equal(codes, G2 @ code @ G2.T)
                        np.testing.assert_array_equal(steps, step / 4)
                    else:
                        target = (G2 @ values.astype(np.float64) @ G2.T) / 4
                        np.testing.assert_array_equal(codes, np.rint(target / step))
                        np.testing.assert_array_equal(steps, step)
                expected[key] = metrics(values, codes, steps)
                assert expected[key] == case["metrics"], (identity["layer"], key)
                totals.setdefault(key, []).append(expected[key])
        report["operators"].append(
            dict(
                layer=identity["layer"],
                filters_checked=row["sampled_filters"],
                exact_floor_entries_checked=16 * row["sampled_filters"],
                cases_checked=len(expected),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"independent layer {len(report['operators'])}: {identity['layer']}",
            flush=True,
        )
    assert len(report["operators"]) == len(parent["operators"]) == 24
    pooled = {key: pooled_metrics(rows) for key, rows in totals.items()}
    assert pooled == parent["pooled"]
    report.update(
        status="complete",
        pooled=pooled,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
