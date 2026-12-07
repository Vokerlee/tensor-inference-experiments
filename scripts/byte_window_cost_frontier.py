"""Exact work-count envelopes, with all thresholds as baseline controls.

Costs are symbolic array-vector units, not joules or target cycles. Weight-row
service is priced by a nonnegative ratio; ordinary integer-center work may
also be priced. Observer, descriptors, bank conflicts and retention are NOT
free: their measured counts are retained, and this envelope gives only their
maximum affordable extra cost before any apparent advantage disappears.
"""

from fractions import Fraction


def coefficients(work, center_cost):
    return (
        Fraction(work["low_vectors"] + work["high_vectors"])
        + center_cost * work["nonzero_integer_center_vectors"],
        work["sparse_weight_rows"],
    )


def score(work, weight_row_cost, center_cost):
    fixed, slope = coefficients(work, center_cost)
    return fixed + slope * weight_row_cost


def winner(controls, weight_row_cost, center_cost):
    return min(
        controls,
        key=lambda key: (score(controls[key], weight_row_cost, center_cost), key),
    )


def envelope(controls, *, center_cost=Fraction(0)):
    """Return every interval with a fixed best baseline and best allowed action.

    Exact rational intersections include all pairs. There is no per-context
    oracle: each line is one FIXED family/threshold across the entire group.
    """
    if (
        not controls
        or center_cost < 0
        or any(
            min(
                work[key]
                for key in (
                    "low_vectors",
                    "high_vectors",
                    "sparse_weight_rows",
                    "nonzero_integer_center_vectors",
                )
            )
            < 0
            for work in controls.values()
        )
    ):
        raise ValueError("nonempty nonnegative resource counts required")
    baseline = {
        key: work for key, work in controls.items() if key.startswith("binary/")
    }
    if not baseline:
        raise ValueError("strong binary threshold controls required")
    points = {Fraction(0)}
    lines = [coefficients(work, center_cost) for work in controls.values()]
    for i, (a, b) in enumerate(lines):
        for c, d in lines[i + 1 :]:
            if b != d:
                crossing = (c - a) / (b - d)
                if crossing > 0:
                    points.add(crossing)
    ends = sorted(points)
    result = []
    for first, last in zip(ends, [*ends[1:], None], strict=True):
        sample = (first + last) / 2 if last is not None else first + 1
        pair = (
            winner(baseline, sample, center_cost),
            winner(controls, sample, center_cost),
        )
        if result and (result[-1]["baseline"], result[-1]["selected"]) == pair:
            result[-1]["until"] = str(last) if last is not None else None
        else:
            result.append(
                dict(
                    from_ratio=str(first),
                    until=str(last) if last is not None else None,
                    baseline=pair[0],
                    selected=pair[1],
                )
            )
    return result


def sensitivity(controls):
    # These are dimensionless sensitivity coordinates, not calibrated silicon
    # costs. Keep them exact and expose all unpriced resource differences.
    ratios = (
        Fraction(0),
        Fraction(1, 256),
        Fraction(1, 64),
        Fraction(1, 16),
        Fraction(1, 4),
        Fraction(1),
        Fraction(4),
    )
    result = []
    binary = {key: work for key, work in controls.items() if key.startswith("binary/")}
    for center_cost in (Fraction(0), Fraction(1, 64), Fraction(1)):
        rows = []
        for ratio in ratios:
            base = winner(binary, ratio, center_cost)
            selected = winner(controls, ratio, center_cost)
            old, new = (
                score(controls[base], ratio, center_cost),
                score(controls[selected], ratio, center_cost),
            )
            rows.append(
                dict(
                    weight_row_ratio=str(ratio),
                    baseline=base,
                    selected=selected,
                    baseline_cost=str(old),
                    selected_cost=str(new),
                    work_reduction=float(1 - new / old) if old else 0,
                    maximum_extra_overhead=str(old - new),
                    resource_deltas={
                        key: controls[selected][key] - controls[base][key]
                        for key in controls[base]
                    },
                )
            )
        result.append(
            dict(
                integer_center_ratio=str(center_cost),
                intervals=envelope(controls, center_cost=center_cost),
                sensitivity=rows,
            )
        )
    return result


def main():
    import argparse
    from pathlib import Path

    from array_evidence_audit import digest
    from experiment_evidence import complete_report, save_report, source_provenance

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        root, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    parent = complete_report(args.audit.parent)
    args.output.resolve().relative_to(root / "results")
    args.output.parent.mkdir(parents=True, exist_ok=False)
    groups = {}
    for key, group in parent["groups"].items():
        # The complete histogram oracle is a ceiling, not an available cheap
        # candidate. Its unpriced search must never win the deployed frontier.
        controls = {
            name: work
            for name, work in group["controls"].items()
            if not name.startswith("oracle/")
        }
        groups[key] = dict(
            source_rows=group["rows"],
            panels=group["panels"],
            controls=controls,
            fronts=sensitivity(controls),
        )
    save_report(
        args.output,
        dict(
            status="complete",
            **provenance,
            scope=__doc__,
            parent_sha256=digest(args.audit),
            groups=groups,
            limitations=[
                "A dimensionless conditional work envelope, not chip energy or execution time.",
                "Best FIXED threshold/family per complete sampled group; not a free per-context oracle or runtime selector.",
                "Unpriced source retention, observer passes, index formats, center updates and bank conflicts consume the stated overhead margin.",
                "Original floating offsets and scale operations remain common to each matched comparison; no floating correction is removed.",
                "No population or whole-model extrapolation from these frozen projection samples.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
